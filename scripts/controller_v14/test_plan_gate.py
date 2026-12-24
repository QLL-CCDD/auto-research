"""Isolated admission and receipt regression checks."""
from contextlib import ExitStack, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
from threading import Barrier
import tempfile
import unittest
from unittest.mock import patch

import continuity
import plan_gate
import plan_strategy
import pulse


class PlanGateTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        data = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.root = root = data / "_scratch" / "case-set" / "controller"
        self.repo = root.resolve().parents[2]
        self.reports = data / "reports"
        self.lane = data / "A2R-CPL"
        self.progress = self.lane / "v1" / "progress.md"
        self.receipts = root / "receipts.jsonl"
        self.binding_path = root / "bindings.json"
        self.generation_path = root / "renewal_20261219" / "generation.json"
        self.path = root / "plans" / "current" / "CPL.json"
        self.strategy_path = root / "plans" / "strategy" / "CPL.json"
        self.review_dir = root / "reviews"
        for folder in (self.path.parent, self.progress.parent, self.reports, self.generation_path.parent,
                       self.strategy_path.parent, self.review_dir):
            folder.mkdir(parents=True)

        lanes = {code: dict(id="fixture-" + code, state="active") for code in continuity.CODES}
        control = dict(state="active", controller="fixture-hub", heartbeat="fixture-heartbeat",
                       generation="fixture-generation")
        self.binding = dict(control, lanes=lanes)
        self.generation = dict(control, lanes={code: entry["id"] for code, entry in lanes.items()})
        self.write_json(self.binding_path, self.binding)
        self.write_json(self.generation_path, self.generation)
        self.progress.write_text("原版证据", encoding="utf-8")
        self.live = stack.enter_context(patch.object(pulse, "running", return_value=({"CPL": []}, [])))
        self.holds = {}
        self._review_now = datetime.now(timezone.utc).replace(microsecond=0)
        stack.enter_context(patch.multiple(pulse, B=self.binding, LANES=lanes, M=root, D=data,
                                           REPORTS=self.reports, EVENTS=self.receipts, AUTO_HOLD=self.holds))
        stack.enter_context(patch.object(continuity, "history"))
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        self.key = pulse.snapshot("CPL")[0]
        first = dict(id="check1", status="ready", actor="lane_owner", objective="验证原命题",
                     control="已知强对照", fair_inputs="同输入同预算", independent_denominator="独立算例",
                     budget="仅复算现有数据", deliverables=["逐例结果"], criteria="逐例同阈值比较",
                     falsifier="强对照追平", stop="留出污染则停",
                     purpose="mainline", evidence_target="判断是否胜过强对照",
                     opportunity_id="opp", path_id="path", path_basis="当前强基线原对照", followup=None,
                     decisions={
                         "support": dict(action="advance", judgment="保留候选"),
                         "refute": dict(action="stop", judgment="停止目前构造"),
                         "unresolved": dict(action="hold", judgment="记录缺失"),
                     },
                     prerequisites=[])
        second = dict(first, id="check2", status="pending", prerequisites=["check1"])
        self.plan = dict(schema_version=2, plan_id="CPL-fixture", code="CPL", generation=control["generation"],
                         hub=control["controller"], owner=lanes["CPL"]["id"], evidence_key=self.key,
                         idea="A2R-CPL", evidence_gap="待核原证据缺口", hypothesis="原主张说明",
                         hypothesis_id="CPL-original", original_endpoint="减小物理参考下的误差",
                         stage="exploration", previous_acceptance=None,
                         independent_feedback=dict(opinions=[], no_opinion_reason="当前无相关独立意见"),
                         value=dict(upside=dict(source="双端误差差距", unit="unknown"),
                                    cost="一个只读回合", alternative="保持未决", why_now="先核存量"),
                         opportunities=[dict(id="opp", claim="原机制可改善双端误差", potential="high",
                                             state="open", revisit="出现独立证据时", review=None,
                                             deferred_reason=None)],
                         idea_change="none", tasks=[first, second])
        self.subject = dict(idea=self.plan["idea"], hypothesis_id=self.plan["hypothesis_id"],
                            original_endpoint=self.plan["original_endpoint"], mechanism=self.plan["hypothesis"],
                            target="原端点的净差", scope="固定协议下的独立底样", comparator="已知强对照")
        self.strategy = dict(schema_version=1, subject=self.subject, closeout=None, signals=[],
                             decision=dict(state="continue", reason="仅限已授权主线", gates=None,
                                           review=None, baseline=None),
                             opportunities={"opp": dict(oracle="模拟上界", visible_information="在线可见输入",
                                                        sensitivity="核过留出切片", cost="同预算",
                                                        alternative="强无学习基线", basis="online_feasible",
                                                        evidence=["已有独立组试验"])})
        self.strategy["research"] = self.review()
        self.write_strategy()

    def write_json(self, path, value):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def write_plan(self):
        self.write_json(self.path, self.plan)

    def write_strategy(self):
        self.strategy.update({key: self.plan[key] for key in ("code", "plan_id", "hub", "generation")})
        self.write_json(self.strategy_path, self.strategy)

    def pointer(self, path):
        return dict(path=path.relative_to(self.repo).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def review(self, trigger_hash=None, *, name="initial", decision="continue"):
        cid = "12345678-1234-1234-1234-123456789abc"
        session = self.review_dir / "session.json"
        now = self._review_now
        self.write_json(session, dict(id=cid, codex="independent",
                                      at=(now - timedelta(days=1)).isoformat()))
        response = self.review_dir / (name + ".response.json")
        answer = [f"Subject-SHA256: {plan_strategy.fingerprint(self.subject)}", f"Decision: {decision}"]
        if trigger_hash is not None:
            answer.append(f"Trigger-SHA256: {trigger_hash}")
        dimensions = {}
        for key in sorted(plan_strategy.DIMENSIONS):
            excerpt = f"{key} A substantive finding with specific units and limitations on a real baseline."
            source = f"https://example.org/paper/{key}"
            answer.extend((excerpt, source))
            dimensions[key] = dict(excerpt=excerpt, sources=[source])
        self.write_json(response, dict(conversation_id=cid, status="SUCCESS", response="\n".join(answer)))
        return dict(response=self.pointer(response), session=self.pointer(session), case=None,
                    conversation_id=cid, expires_at=(now + timedelta(days=30)).isoformat(), dimensions=dimensions)

    def check(self, **options):
        return plan_gate.check(pulse, "CPL", **options)

    def record(self, action, note="", key=None):
        pulse.record(action, "CPL", self.key if key is None else key, note)

    def acceptance(self, *, impact="unchanged", failure_scope="implementation", discovered=()):
        prepare = [row for row in pulse.receipts() if row["action"] == "prepare"][-1]
        event = prepare["key"]
        outcomes = {
            path_id: dict(impact=impact, failure_scope=failure_scope, judgment="复核后的判断",
                          evidence=["原版逐例表"])
            for path_id in prepare.get("science", {}).get("batch_paths", [])
        }
        record = dict(schema_version=1, code="CPL", event=event, plan_id=prepare["plan_id"],
                      plan_stable_sha256=prepare["plan_stable_sha256"], hub=self.plan["hub"],
                      generation=prepare.get("science", {}).get("generation"),
                      evidence=["原交付回执和 HUB 复核"], opportunities=list(discovered), paths=outcomes)
        if "science" not in prepare:
            record["migration"] = dict(source="原批验收原件", limits="旧批没有可重建的路径计数")
        return record

    def write_acceptance(self, record):
        path = self.root / "plans" / "acceptance" / (record["event"] + ".json")
        path.parent.mkdir(exist_ok=True)
        self.write_json(path, record)
        self.plan["previous_acceptance"] = dict(event=record["event"],
                                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        paths = record["paths"]
        sequence = len({row["key"] for row in pulse.receipts() if row["action"] == "prepare"})
        dataset = ["fixture original result"]
        self.strategy["closeout"] = dict(
            event=record["event"], acceptance_sha256=self.plan["previous_acceptance"]["sha256"],
            dimensions={key: dict(judgment="Recorded independently", evidence=dataset)
                        for key in plan_strategy.RESULTS},
            versions=[dict(version=f"v{sequence}", kind="research", stage="stage-1", stage_complete=False,
                           endpoint=dict(net=0.3, interval=[0.1, 0.5], win_rate=0.6,
                                         guardrails=True, evidence=dataset),
                           proxy_improved=False, oracle_gain_pct=None, online_delta=None, evidence=dataset)]
            if any(result["impact"] != "not_run" for result in paths.values()) else [],
            reviews=[], resources=dict(used="0 GPU hours", excluded="none"),
            goal_shift=None, evidence=dataset)
        self.write_strategy()
        return path

    def next_plan(self, plan_id, acceptance=None):
        self.progress.write_text("版本证据 " + plan_id, encoding="utf-8")
        self.key = self.plan["evidence_key"] = pulse.snapshot("CPL")[0]
        self.plan["plan_id"] = plan_id
        if acceptance is not None:
            self.write_acceptance(acceptance)
        else:
            self.write_strategy()
        self.write_plan()

    def accept(self):
        self.record("prepare")
        self.record("accepted", "progress.md")

    def test_missing_and_malformed_plan_refuse_prepare_without_receipt(self):
        for content in (None, "", "[]", '{"plan_id":"a","plan_id":"b"}', "{}"):
            with self.subTest(content=content):
                if content is not None:
                    self.path.write_text(content, encoding="utf-8")
                self.assertFalse(self.check()["ok"])
                with self.assertRaisesRegex(SystemExit, "母窗清单未通过"):
                    self.record("prepare")
                self.assertFalse(self.receipts.exists())

    def test_hypothesis_is_required_for_prepare(self):
        without_hypothesis = dict(self.plan)
        del without_hypothesis["hypothesis"]
        invalid = [without_hypothesis] + [dict(self.plan, hypothesis=value)
                                         for value in ("", "   ", None)]
        for plan in invalid:
            with self.subTest(hypothesis=plan.get("hypothesis", "missing")):
                self.write_json(self.path, plan)
                self.assertFalse(self.check()["ok"])
                with self.assertRaisesRegex(SystemExit, "母窗清单未通过"):
                    self.record("prepare")
                self.assertFalse(self.receipts.exists())

    def test_binding_idea_and_evidence_mismatch(self):
        invalid = dict(schema_version=True, hub="former-hub", owner="former-owner",
                       generation="old", code="PRE", evidence_key="CPL-v2-0123456789abcdef",
                       idea="A2R-PRE", idea_change="approved", evidence_gap="")
        original = self.plan.copy()
        for field, value in invalid.items():
            with self.subTest(field=field):
                self.plan = dict(original, **{field: value})
                self.write_plan()
                self.assertFalse(self.check()["ok"])
        self.plan = original
        self.write_plan()
        self.assertFalse(self.check(key="CPL-v2-0123456789abcdef")["ok"])
        self.write_json(self.generation_path, dict(self.generation, generation="other"))
        self.assertFalse(self.check()["ok"])
        self.write_json(self.generation_path, self.generation)
        self.write_json(self.binding_path, dict(self.binding, state="paused"))
        self.assertFalse(self.check()["ok"])

    def test_empty_bad_and_nonexecutable_tasks(self):
        tasks = self.plan["tasks"]
        bad_tasks = [[], [{}], [dict(tasks[0], status="stopped")],
                     [dict(tasks[0], actor="HUB")], [dict(tasks[0], budget="")],
                     [dict(tasks[0], deliverables=[])], [dict(tasks[0], prerequisites=["missing"])],
                     [tasks[0], tasks[0]], [dict(tasks[0], prerequisites=["check2"]), tasks[1]],
                     [dict(tasks[0], status="pending"), dict(tasks[1], status="ready")]]
        for bad in bad_tasks:
            with self.subTest(tasks=bad):
                self.plan["tasks"] = bad
                self.write_plan()
                self.assertFalse(self.check()["ok"])

    def test_stop_and_occupancy_remain_in_force(self):
        self.write_plan()
        self.holds["CPL"] = "用户暂停"
        self.assertFalse(self.check()["ok"])
        with self.assertRaisesRegex(SystemExit, "禁止自动接续"):
            self.record("prepare")
        self.holds.clear()
        self.live.return_value = ({"CPL": [19]}, [])
        with self.assertRaisesRegex(SystemExit, "occupancy"):
            self.record("prepare")
        self.live.return_value = ({"CPL": []}, [19])
        with self.assertRaisesRegex(SystemExit, "occupancy"):
            self.record("prepare")
        self.live.return_value = ({"CPL": []}, [])
        self.progress.write_text("记录 接续｜收束｜末轮证据", encoding="utf-8")
        self.key = self.plan["evidence_key"] = pulse.snapshot("CPL")[0]
        self.write_plan()
        with self.assertRaisesRegex(SystemExit, "stop or closeout"):
            self.record("prepare")
        self.assertFalse(self.receipts.exists())

    def test_prepare_records_digests_and_preserves_duplicate_protection(self):
        self.write_plan()
        self.assertEqual(self.check()["tasks"], ["check1"])
        self.record("prepare")
        saved, = pulse.receipts()
        self.assertEqual(saved["plan_id"], self.plan["plan_id"])
        self.assertEqual(saved["plan_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(SystemExit, "existing event"):
            self.record("prepare")
        self.record("sent", "round-id")
        self.record("accepted", "progress.md")
        with self.assertRaisesRegex(SystemExit, "existing event"):
            self.record("prepare")
        with self.assertRaisesRegex(SystemExit, "new recovery evidence"):
            self.record("prepare", key=self.key + "-resume-new")
        with self.assertRaisesRegex(SystemExit, "already has a delivery"):
            self.record("prepare", "candidate recovery", key=self.key + "-resume-new")
        self.assertEqual(len(list(pulse.receipts())), 3)

    def test_item_proof_handles_initial_delivery_and_unsent(self):
        self.write_plan()
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])
        self.record("prepare")
        self.assertFalse(self.check(item="check1")["ok"])
        self.assertFalse(self.check(item="check1", event=self.key + "-resume-wrong")["ok"])
        self.assertFalse(self.check(event=self.key)["ok"])
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])
        self.record("sent", "round-id")
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])
        self.record("unsent", "confirmed undelivered")
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])
        self.record("prepare")
        self.record("accepted", "progress.md")
        self.assertTrue(self.check(item="check1")["ok"])
        self.assertTrue(self.check(item="check1", event=self.key)["ok"])

    def test_item_revalidation_keeps_accepted_scope_with_new_evidence(self):
        self.write_plan()
        self.record("prepare")
        self.record("accepted", "progress.md")
        self.progress.write_text("原版证据与第一项回执", encoding="utf-8")
        new_key = pulse.snapshot("CPL")[0]
        self.plan["tasks"][1]["status"] = "ready"
        self.write_plan()
        self.assertFalse(self.check(item="check2")["ok"])
        self.assertTrue(self.check(item="check1", key=new_key)["ok"])
        self.plan["tasks"][0]["status"] = "done"
        self.write_plan()
        self.assertFalse(self.check()["ok"])
        self.assertFalse(self.check(item="check1")["ok"])
        self.assertFalse(self.check(item="check2", key=self.key)["ok"])
        self.assertIn("not authorized", self.check(item="check2", key=new_key)["reason"])
        self.assertIn("not authorized", self.check(item="check2", event=self.key)["reason"])
        self.plan["tasks"][1]["budget"] = "修改已接受范围"
        self.write_plan()
        self.assertFalse(self.check(item="check2")["ok"])
        self.plan["tasks"][1]["budget"] = self.plan["tasks"][0]["budget"]
        self.write_plan()
        self.progress.write_text("接续|停令|用户要求暂停", encoding="utf-8")
        self.assertFalse(self.check(item="check2")["ok"])

    def test_item_checks_latest_lane_owner_and_original_generation(self):
        self.write_plan()
        self.accept()
        rows = list(pulse.receipts())
        self.assertTrue(self.check(item="check1", event=self.key, rows=rows)["ok"])
        wrong = deepcopy(rows)
        wrong[0]["science"]["generation"] = "older-generation"
        self.assertFalse(self.check(item="check1", event=self.key, rows=wrong)["ok"])
        wrong = deepcopy(rows)
        wrong[1]["owner"] = "different-owner"
        self.assertFalse(self.check(item="check1", event=self.key, rows=wrong)["ok"])
        other_key = self.key + "-resume-new-owner"
        other = dict(rows[0], owner="other-owner", key=other_key)
        latest = dict(rows[1], owner="other-owner", key=other_key)
        self.assertFalse(self.check(item="check1", event=self.key, rows=[*rows, other, latest])["ok"])
        unsent = dict(latest, action="unsent")
        self.assertTrue(self.check(item="check1", event=self.key, rows=[*rows, other, unsent])["ok"])

    def test_start_is_atomic_and_acceptance_closes_all_items(self):
        self.plan["tasks"][1].update(status="ready", prerequisites=[])
        self.write_plan()
        self.record("prepare")

        def start(item):
            return plan_gate.start(pulse, "CPL", item=item, event=self.key)

        target = plan_gate.start_path(pulse, self.key, "check1")
        self.assertFalse(start("check1")["ok"])
        self.assertFalse(target.parent.exists())
        self.record("sent", "round-id")
        self.assertFalse(start("check1")["ok"])
        self.record("accepted", "progress.md")
        self.assertTrue(self.check(item="check1")["ok"])
        self.assertFalse(target.parent.exists())
        self.assertFalse(plan_gate.start(pulse, "CPL", item="check1")["ok"])
        barrier = Barrier(2, timeout=10)
        check = plan_gate.check

        def simultaneously_checked(*args, **kwargs):
            result = check(*args, **kwargs)
            barrier.wait()
            return result

        with patch.object(plan_gate, "check", side_effect=simultaneously_checked):
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(start, ("check1", "check1")))
        self.assertEqual(sum(result["ok"] for result in results), 1)
        self.assertIn("already has a start record", self.check(item="check1")["reason"])
        self.assertEqual(plan_gate.read_object(target.read_bytes())["item"], "check1")
        self.assertEqual(len(list(target.parent.iterdir())), 1)
        self.assertTrue(self.check(item="check2")["ok"])
        self.write_acceptance(self.acceptance())
        self.assertIn("batch already has an acceptance", start("check2")["reason"])

    def test_item_rejects_superseded_delivery(self):
        self.write_plan()
        self.record("prepare")
        self.record("accepted", "progress.md")
        original = deepcopy(self.plan)
        key = self.key
        self.next_plan("new-plan", self.acceptance())
        self.record("prepare")
        self.plan = original
        self.write_plan()
        self.assertFalse(self.check(item="check1")["ok"])
        self.assertFalse(self.check(item="check1", event=key)["ok"])

    def test_old_receipts_close_without_plan_or_change_to_ledger_format(self):
        old = dict(key=self.key, code="CPL", action="prepare", owner=self.plan["owner"])
        self.receipts.write_text(json.dumps(old) + "\n", encoding="utf-8")
        self.holds["CPL"] = "用户停令"
        self.record("sent", "round-id")
        self.record("unsent", "confirmed undelivered")
        with self.receipts.open("a", encoding="utf-8") as out:
            out.write(json.dumps(old) + "\n")
        self.record("accepted", "progress.md")
        rows = list(pulse.receipts())
        self.assertEqual([row["action"] for row in rows],
                         ["prepare", "sent", "unsent", "prepare", "accepted"])
        self.assertTrue(all("plan_id" not in row for row in rows))
        self.holds.clear()
        self.write_plan()
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])

    def test_scientific_fields_and_different_decisions_are_required(self):
        original = deepcopy(self.plan)
        for field in plan_gate.plan_science.PLAN_FIELDS:
            with self.subTest(field=field):
                self.plan = deepcopy(original)
                del self.plan[field]
                self.write_plan()
                self.assertFalse(self.check()["ok"])
        self.plan = original
        self.plan["tasks"][0]["decisions"]["support"]["action"] = "continue"
        self.plan["tasks"][0]["decisions"]["refute"]["action"] = "continue"
        self.write_plan()
        self.assertIn("same decision", self.check()["reason"])
        self.plan["tasks"][0]["decisions"]["refute"]["action"] = "stop"
        self.write_plan()
        self.assertTrue(self.check()["ok"])
        self.plan["tasks"][0]["purpose"] = ["mainline"]
        self.write_plan()
        self.assertIn("invalid task purpose", self.check()["reason"])

    def test_independent_feedback_and_executable_confirmation_required(self):
        self.plan["independent_feedback"]["no_opinion_reason"] = None
        self.write_plan()
        self.assertIn("no available independent feedback", self.check()["reason"])
        self.plan["independent_feedback"]["opinions"] = [
            dict(evidence=["独立窗的反例原件"], disposition="partial", rationale="采纳强对照，样本另加隔离")
        ]
        self.plan["stage"] = "confirmation"
        self.plan["tasks"][1]["purpose"] = "confirm"
        self.write_plan()
        self.assertIn("executable confirm", self.check()["reason"])
        self.plan["tasks"][0]["purpose"] = "confirm"
        self.write_plan()
        self.assertTrue(self.check()["ok"])

    def test_successor_requires_latest_signed_acceptance(self):
        self.write_plan()
        self.record("prepare")
        self.record("sent", "round-id")
        self.next_plan("next")
        self.assertIn("unresolved lane delivery", self.check()["reason"])
        old_event = list(pulse.receipts())[0]["key"]
        self.record("accepted", "progress.md", key=old_event)
        self.assertIn("previous_acceptance", self.check()["reason"])
        record = self.acceptance()
        self.plan["previous_acceptance"] = dict(event=self.key, sha256="0" * 64)
        self.write_plan()
        self.assertIn("latest accepted", self.check()["reason"])
        path = self.write_acceptance(record)
        self.write_plan()
        path.write_bytes(path.read_bytes() + b" ")
        self.assertIn("signed digest", self.check()["reason"])
        self.write_acceptance(dict(record, plan_id="other-plan"))
        self.write_plan()
        self.assertIn("does not match", self.check()["reason"])
        self.write_acceptance(dict(record, generation="other-generation"))
        self.write_plan()
        self.assertIn("generation", self.check()["reason"])
        self.write_acceptance(dict(record, paths={}))
        self.write_plan()
        self.assertIn("cover the delivered batch", self.check()["reason"])
        self.write_acceptance(record)
        self.write_plan()
        self.assertTrue(self.check()["ok"])

    def test_acceptance_hub_survives_handoff_and_records_successor_review(self):
        self.write_plan()
        self.accept()
        record = self.acceptance()
        self.binding["controller"] = self.generation["controller"] = self.plan["hub"] = "successor"
        self.binding["generation"] = self.generation["generation"] = self.plan["generation"] = "next-generation"
        self.write_json(self.binding_path, self.binding)
        self.write_json(self.generation_path, self.generation)
        self.next_plan("next", record)
        self.assertTrue(self.check()["ok"])
        record["hub"] = "successor"
        self.write_acceptance(record)
        self.write_plan()
        self.assertIn("handoff evidence", self.check()["reason"])
        record["handoff_evidence"] = ["交接末条与接班母窗复核"]
        self.write_acceptance(record)
        self.write_plan()
        self.assertTrue(self.check()["ok"])

    def test_writing_cannot_reuse_a_research_path(self):
        self.write_plan()
        self.accept()
        self.plan["stage"] = "writing"
        for task in self.plan["tasks"]:
            task["purpose"] = "writing_evidence"
        self.plan["opportunities"][0]["deferred_reason"] = "本批整理证据，等母窗核原始终点"
        self.next_plan("writing", self.acceptance())
        self.assertIn("retain its opportunity, basis", self.check()["reason"])
        for task in self.plan["tasks"]:
            task.update(path_id="write", path_basis="归纳既有原始终点的材料")
        self.write_plan()
        self.assertTrue(self.check()["ok"])

    def test_carried_and_discovered_opportunities_need_explicit_review(self):
        new = dict(self.plan["opportunities"][0], id="new", claim="另一个待检机制")
        self.write_plan()
        self.accept()
        self.next_plan("next", self.acceptance(discovered=[new]))
        self.assertIn("carried opportunity new", self.check()["reason"])
        self.plan["opportunities"].append(new)
        self.plan["opportunities"][0]["potential"] = "regular"
        self.write_plan()
        self.assertIn("requires a new review", self.check()["reason"])
        self.plan["opportunities"][0]["review"] = dict(
            reason="失败仅及原实现，资源优先给有可见信息的改路",
            negated_scope="原读出在固定独立留出上无净益",
            residual_value="机制在不同可见输入下仍待检", alternative="先做强解析对照",
            evidence=["旧实现失败分母与朴素对照"])
        new["deferred_reason"] = "先核当前机制，待独立原件齐全后再裁决"
        self.write_plan()
        self.assertTrue(self.check()["ok"])
        self.plan["original_endpoint"] = "替换为代理目标"
        self.write_plan()
        self.assertIn("original endpoint", self.check()["reason"])

    def test_acceptance_verbatim_carryover_allowed_without_bypassing_review(self):
        self.write_plan()
        self.accept()
        verbatim = dict(self.plan["opportunities"][0],
                        deferred_reason="基础设施预检阻断，保持原机会状态不改判",
                        revisit="待下次实测复核")
        self.next_plan("verbatim-carryover", self.acceptance(impact="not_run",
                                                             failure_scope="infrastructure",
                                                             discovered=[verbatim]))
        self.assertTrue(self.check()["ok"])
        self.plan["opportunities"][0]["potential"] = "regular"
        self.write_plan()
        self.assertIn("requires a new review", self.check()["reason"])

        self.plan["opportunities"][0]["potential"] = "high"
        tampered = dict(verbatim, potential="regular")
        self.write_acceptance(self.acceptance(impact="not_run",
                                              failure_scope="infrastructure",
                                              discovered=[tampered]))
        self.write_plan()
        self.assertIn("new stable IDs", self.check()["reason"])

        tampered_claim = dict(verbatim, claim="篡改后的机会主张")
        self.write_acceptance(self.acceptance(impact="not_run",
                                              failure_scope="infrastructure",
                                              discovered=[tampered_claim]))
        self.write_plan()
        self.assertIn("new stable IDs", self.check()["reason"])

    def test_two_unchanged_batches_block_same_path_across_interleaved_work(self):
        original_task = deepcopy(self.plan["tasks"][0])
        self.plan["tasks"] = [original_task]
        self.write_plan()
        self.accept()
        self.plan["tasks"] = [dict(original_task, path_id="independent",
                                  path_basis="对照绝对物理参考", purpose="countercheck")]
        self.next_plan("interleaved", self.acceptance())
        self.assertEqual(self.check()["science"]["paths"]["path"]["no_increment"], 1)
        self.accept()
        self.plan["tasks"] = [original_task]
        self.next_plan("second-same-path", self.acceptance(impact="changed", failure_scope="none"))
        self.accept()
        self.next_plan("third-same-path", self.acceptance())
        self.assertIn("two batches", self.check()["reason"])
        self.plan["tasks"] = [dict(original_task, path_id="renamed")]
        self.write_plan()
        self.assertIn("renames an existing path", self.check()["reason"])
        other = dict(self.plan["opportunities"][0], id="other", claim="另一个有待核实的机会",
                     potential="regular")
        self.plan["opportunities"].append(other)
        self.plan["opportunities"][0]["deferred_reason"] = "本批核另一机会"
        self.plan["tasks"][0]["opportunity_id"] = "other"
        self.write_plan()
        self.assertIn("renames an existing path", self.check()["reason"])
        self.plan["tasks"][0]["opportunity_id"] = "opp"
        self.plan["tasks"][0]["path_basis"] = "对照双端误差与分母缺件"
        self.write_plan()
        self.assertIn("distinct follow-up and new evidence", self.check()["reason"])
        self.plan["tasks"][0]["purpose"] = "correction"
        self.plan["tasks"][0]["followup"] = {
            "diff_from_stopped_path": "原对照只有完整底样，此项复核缺件能否改变解释",
            "new_evidence_ref": ["新归档的逐底样缺失表"],
        }
        self.write_plan()
        self.assertTrue(self.check()["ok"])
        self.plan["tasks"] = [original_task]
        self.write_acceptance(self.acceptance(impact="not_run", failure_scope="infrastructure"))
        self.write_plan()
        self.assertEqual(self.check()["science"]["paths"]["path"]["no_increment"], 1)
        self.write_acceptance(self.acceptance(impact="changed", failure_scope="none"))
        self.write_plan()
        self.assertEqual(self.check()["science"]["paths"]["path"]["no_increment"], 0)

    def test_opportunity_counter_crosses_paths_and_ignores_auxiliary_changes(self):
        task = deepcopy(self.plan["tasks"][0])
        self.plan["tasks"] = [task]
        self.write_plan()
        self.accept()
        self.plan["tasks"] = [dict(
            task, path_id="second-path", path_basis="换一个等额基线",
        )]
        self.next_plan("second-path-batch", self.acceptance())
        self.accept()
        self.plan["tasks"] = [dict(task, path_id="aux", path_basis="定位分母字段", purpose="auxiliary")]
        self.next_plan("auxiliary-batch", self.acceptance())
        self.assertIn("needs a reason for no research item", self.check()["reason"])
        self.plan["opportunities"][0]["deferred_reason"] = "分母字段仍对不上，定位结束就回原端点"
        self.write_plan()
        self.accept()
        self.plan["tasks"] = [dict(task, path_id="third-path", path_basis="新路径探查")]
        self.next_plan("third-path-batch", self.acceptance(impact="changed", failure_scope="none"))
        self.assertIn("distinct follow-up and new evidence", self.check()["reason"])
        self.plan["tasks"] = [task]
        self.write_plan()
        self.assertIn("distinct follow-up and new evidence", self.check()["reason"])
        followup = dict(diff_from_stopped_path="改用可在线观测的候选与原离线信息比较",
                        new_evidence_ref=["新独立批次的原始采集表"])
        self.plan["tasks"] = [dict(task, purpose="countercheck", followup=followup)]
        self.write_plan()
        science = self.check()["science"]
        self.assertEqual(science["opportunity_progress"]["opp"]["no_increment"], 2)
        self.assertEqual(science["paths"]["path"]["no_increment"], 1)
        self.assertEqual(science["paths"]["aux"]["no_increment"], 0)
        self.accept()
        self.plan["tasks"][0].update(path_id="fourth-path", path_basis="再换一条路径")
        self.next_plan("fourth-path-batch", self.acceptance(impact="not_run", failure_scope="infrastructure"))
        self.assertIn("prior follow-up evidence", self.check()["reason"])
        self.plan["tasks"] = [dict(task, purpose="countercheck", followup=followup)]
        self.write_plan()
        self.assertIn("prior follow-up evidence", self.check()["reason"])
        self.write_acceptance(self.acceptance(impact="changed", failure_scope="none"))
        self.plan["tasks"] = [task]
        self.write_plan()
        self.assertEqual(self.check()["science"]["opportunity_progress"]["opp"]["no_increment"], 0)

    def test_ever_high_survives_downgrade_and_requires_another_review_on_stop(self):
        self.write_plan()
        self.accept()
        first = self.plan["opportunities"][0]
        review = dict(reason="优先检强对照", negated_scope="单实现失败",
                      residual_value="保留潜在可见信息", alternative="现有解析路径", evidence=["独立留出"])
        first.update(potential="regular", review=review)
        self.next_plan("downgraded", self.acceptance())
        self.assertTrue(self.check()["science"]["opportunity_progress"]["opp"]["ever_high"])
        self.accept()
        first["state"] = "stopped"
        second = dict(first, id="second-opp", claim="另一个独立机会", state="open", review=None)
        self.plan["opportunities"].append(second)
        task = dict(self.plan["tasks"][0], opportunity_id="second-opp", path_id="second-opp-path",
                    path_basis="另一个问题的原始终点")
        self.plan["tasks"] = [task]
        self.next_plan("stopped", self.acceptance())
        self.assertIn("requires a new review", self.check()["reason"])
        first["review"] = dict(review, negated_scope="只否定此实现，保留最强基线下的机制待证范围")
        self.write_plan()
        self.assertTrue(self.check()["ok"])

    def test_legacy_batch_can_close_and_migrate_without_new_v1_execution(self):
        v2 = deepcopy(self.plan)
        legacy = {name: value for name, value in self.plan.items() if name not in plan_gate.plan_science.PLAN_FIELDS}
        legacy["schema_version"] = 1
        legacy["tasks"] = [
            dict({name: value for name, value in task.items() if name not in plan_gate.plan_science.TASK_FIELDS},
                 branch="旧单原分支")
            for task in legacy["tasks"]
        ]
        self.plan = legacy
        self.write_plan()
        with self.assertRaisesRegex(SystemExit, "schema v1"):
            self.record("prepare")
        old = dict(key=self.key, code="CPL", action="prepare", owner=legacy["owner"],
                   plan_id=legacy["plan_id"], plan_stable_sha256=plan_gate.stable_sha256(legacy),
                   plan_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.receipts.write_text(json.dumps(old) + "\n", encoding="utf-8")
        self.record("sent", "round-id")
        self.record("accepted", "progress.md")
        self.assertIn("schema v1", self.check(item="check1")["reason"])
        self.plan = v2
        self.next_plan("migrated", self.acceptance())
        self.assertTrue(self.check()["ok"])

    def test_cli_exit_status_and_json(self):
        self.assertEqual(plan_gate.main(["check", "CPL"]), 1)
        self.write_plan()
        self.assertEqual(plan_gate.main(["check", "CPL", "--key", self.key]), 0)
        self.assertEqual([json.loads(line)["ok"] for line in self.output.getvalue().splitlines()],
                         [False, True])
        self.assertFalse(self.receipts.exists())

    def test_missing_stale_mismatched_or_failed_research_blocks_dispatch(self):
        self.write_plan()
        self.strategy_path.unlink()
        self.assertFalse(self.check()["ok"])
        original = deepcopy(self.strategy["research"])
        for field, value in (
                ("expires_at", "2021-01-01T00:00:00Z"),
                ("conversation_id", "aaaaaaaa-1234-1234-1234-123456789abc"),
                ("dimensions", {}),
                ("response", dict(original["response"], sha256="0" * 64))):
            with self.subTest(field=field):
                self.strategy["research"] = dict(original, **{field: value})
                self.write_strategy()
                self.assertFalse(self.check()["ok"])
        path = self.repo / original["response"]["path"]
        saved = plan_gate.read_object(path.read_bytes())
        for change in (dict(status="FAILURE"), dict(response=""),
                       dict(denied_actions=[{"action": "read"}]), dict(response="Generic uncited answer"),
                       dict(response=saved["response"].replace("Decision: continue", "Decision: stop")),
                       dict(response=saved["response"].replace("Decision: continue", "Decision: pivot")),
                       dict(response=saved["response"].replace("Decision: continue", "Decision: baseline_once")),
                       dict(response=saved["response"].replace("Decision: continue", ""))):
            with self.subTest(change=change):
                self.write_json(path, dict(saved, **change))
                self.strategy["research"] = dict(original, response=self.pointer(path))
                self.write_strategy()
                self.assertFalse(self.check()["ok"])
        self.write_json(path, saved)
        self.strategy["research"] = dict(original, response=self.pointer(path))
        self.strategy["research"]["dimensions"]["neighbors"]["sources"] = ["https://example.org/never-cited"]
        self.write_strategy()
        self.assertIn("citation is missing", self.check()["reason"])
        self.strategy["research"] = deepcopy(original)
        session = self.repo / original["session"]["path"]
        old = plan_gate.read_object(session.read_bytes())
        old["at"] = "2020-01-01T00:00:00Z"
        self.write_json(session, old)
        self.strategy["research"].update(expires_at="2099-01-01T00:00:00Z", session=self.pointer(session))
        self.write_strategy()
        self.assertIn("expired", self.check()["reason"])

    def test_same_research_record_reuses_only_exact_subject(self):
        self.write_plan()
        self.accept()
        self.next_plan("same-subject", self.acceptance())
        self.assertTrue(self.check()["ok"])
        self.subject["comparator"] = "更强无学习对照"
        for task in self.plan["tasks"]:
            task["control"] = self.subject["comparator"]
        self.write_plan()
        self.write_strategy()
        self.assertIn("does not match this research subject", self.check()["reason"])
        self.strategy["research"] = self.review(name="new-comparator")
        self.write_strategy()
        self.assertTrue(self.check()["ok"])

    def test_pre_dispatch_red_lights_and_durable_inflight_hold(self):
        self.write_plan()
        for rule in plan_strategy.RULES:
            with self.subTest(rule=rule):
                self.strategy["signals"] = [dict(rule=rule, finding="明确证据", evidence=["已核原件"])]
                self.write_strategy()
                self.assertIn("strategic red light", self.check()["reason"])
        self.strategy["signals"] = []
        self.write_strategy()
        self.accept()
        frozen = self.strategy_path.read_bytes()
        self.strategy["signals"] = [dict(rule="R2", finding="代理好但终点持平", evidence=["独立分母"]) ]
        self.write_strategy()
        self.assertIn("new strategic red light", self.check(item="check1", event=self.key)["reason"])
        report = plan_gate.strategic_status(pulse, "CPL", hold=True)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["triggers"]), 1)
        self.strategy_path.write_bytes(frozen)
        self.assertFalse(plan_gate.start(pulse, "CPL", item="check1", event=self.key)["ok"])
        self.assertFalse(plan_gate.start_path(pulse, self.key, "check1").exists())

    def test_version_and_stage_thresholds_with_guardrails_and_structural_rejections(self):
        history = plan_strategy.initial_history()
        row = dict(version="v1", kind="research", stage="first", stage_complete=False, endpoint=None,
                   proxy_improved=False, oracle_gain_pct=None, online_delta=None, evidence=["original"])
        for index in range(1, 6):
            row["version"] = f"v{index}"
            red = plan_strategy.record_version(history, row, "batch-one")
            self.assertEqual([entry["rule"] for entry in red], ["R1"] if index == 5 else [])
        for index, stage in enumerate(("first", "second"), 6):
            row.update(version=f"v{index}", stage=stage, stage_complete=True)
            red = plan_strategy.record_version(history, row, "batch-two")
            self.assertEqual([entry["rule"] for entry in red], ["R1"] if index == 7 else [])
        plan_strategy.review_checkpoint(history, {"R1"})
        row.update(version="v8", stage="third", stage_complete=False, oracle_gain_pct=15, online_delta=-0.1,
                   proxy_improved=True, endpoint=dict(net=-0.1, interval=[-0.3, 0.1], win_rate=0.4,
                                                      guardrails=False, evidence=["endpoint measurements"]))
        self.assertEqual({entry["rule"] for entry in plan_strategy.record_version(history, row, "batch-three")},
                         {"R2", "R4"})
        self.assertEqual(history["version_streak"], 8)
        row.update(version="v9", endpoint=dict(net=0.3, interval=[0, 0.5], win_rate=0.5,
                                               guardrails=True, evidence=["endpoint measurements"]),
                   oracle_gain_pct=None, online_delta=None, proxy_improved=False)
        plan_strategy.record_version(history, row, "batch-three")
        self.assertEqual(history["version_streak"], 9)
        row["version"] = "v10"
        row["endpoint"]["interval"] = [0.1, 0.5]
        plan_strategy.record_version(history, row, "batch-three")
        self.assertEqual(history["version_streak"], 0)
        verdict = dict(id="r1", verdict="weak_reject", structural=True, evidence=["review"])
        self.assertEqual(plan_strategy.record_reviews(history, [verdict], "batch-three"), [])
        self.assertEqual([item["rule"] for item in plan_strategy.record_reviews(
            history, [dict(verdict, id="r2", verdict="reject")], "batch-four")], ["R5"])

    def test_unrelated_review_does_not_move_threshold_and_other_r1_threshold_stays(self):
        history = plan_strategy.initial_history()
        history.update(version_streak=4, stage_streak=1, review_streak=1)
        plan_strategy.review_checkpoint(history, {"R2", "R4"})
        self.assertEqual(history["thresholds"], dict(version=5, stage=2, review=2))
        history["stage_streak"] = 2
        plan_strategy.review_checkpoint(history, {"R1"})
        self.assertEqual(history["thresholds"], dict(version=5, stage=4, review=2))

    def test_resume_uses_same_full_agy_answer_for_research_and_reassessment(self):
        self.write_plan()
        self.accept()
        self.next_plan("restore-original", self.acceptance())
        self.strategy["closeout"]["goal_shift"] = "曾考虑从原端点转为代理指标"
        self.strategy["decision"]["state"] = "resume"
        self.strategy["decision"]["reason"] = "母窗明确放弃转向并维持原题"
        self.write_strategy()
        assessment = plan_gate.strategic_status(pulse, "CPL", hold=True)
        self.assertTrue(assessment["ok"])
        self.assertEqual({entry["rule"] for entry in assessment["triggers"].values()}, {"R3"})
        gates = {key: dict(status="pass", finding="原题边界仍成立", evidence=["独立审查原件"])
                 for key in plan_strategy.GATES}
        self.strategy["decision"].update(gates=gates, review=self.strategy["research"])
        self.write_strategy()
        self.assertIn("does not cover these trigger records", self.check()["reason"])
        updated = self.review(assessment["trigger_sha256"], name="reassessment")
        self.strategy["research"] = self.strategy["decision"]["review"] = updated
        self.write_strategy()
        self.accept()
        self.assertTrue(self.check(item="check1", event=self.key)["ok"])
        self.subject["scope"] = "从机制判断扩到新范围"
        self.write_strategy()
        self.assertFalse(self.check(item="check1", event=self.key)["ok"])

    def test_once_numerical_baseline_cannot_be_reissued_or_advance_without_reassessment(self):
        self.plan["tasks"] = [dict(self.plan["tasks"][0], purpose="countercheck")]
        self.write_plan()
        self.strategy["signals"] = [dict(rule="R1", finding="强对照追平", evidence=["同信息原表"])]
        self.write_strategy()
        red = plan_gate.strategic_status(pulse, "CPL", hold=True)
        self.assertTrue(red["ok"])
        gates = {key: dict(status="pass", finding="同题范围内可判", evidence=["原件"])
                 for key in plan_strategy.GATES}
        gates["baseline_headroom"]["status"] = "unresolved"
        updated = self.review(red["trigger_sha256"], name="limited", decision="baseline_once")
        self.strategy["research"] = updated
        self.strategy["decision"].update(state="baseline_once", reason="仅判强无学习基线空间",
                                         gates=gates, review=updated,
                                         baseline=dict(item="check1", scope="同预算无学习基线",
                                                       method="nonlearning_numerical", cost_limit="固定一次",
                                                       stop="单项结果即停", evidence=["独立审查限定"]))
        self.write_strategy()
        self.accept()
        self.assertTrue(plan_gate.start(pulse, "CPL", item="check1", event=self.key)["ok"])
        self.next_plan("renamed-baseline", self.acceptance())
        self.strategy["decision"].update(state="continue", baseline=None)
        self.write_strategy()
        self.assertIn("strategic red light", self.check()["reason"])
        red = plan_gate.strategic_status(pulse, "CPL")
        self.assertTrue(any("one-use" in entry["finding"] for entry in red["triggers"].values()))
        updated = self.review(red["trigger_sha256"], name="updated-baseline", decision="baseline_once")
        self.strategy["decision"].update(state="baseline_once", review=updated,
                                         baseline=dict(item="check1", scope="换号的同一无学习基线",
                                                       method="nonlearning_numerical", cost_limit="固定一次",
                                                       stop="单项结果即停", evidence=["相同对照"]))
        self.write_strategy()
        self.assertIn("unused reservation", self.check()["reason"])

    def test_baseline_once_allows_empirical_probe_and_rejects_unknown_method(self):
        self.plan["tasks"] = [dict(self.plan["tasks"][0], purpose="countercheck")]
        self.write_plan()
        self.strategy["signals"] = [dict(rule="R1", finding="需纯基线实证余量判别", evidence=["同信息原表"])]
        self.write_strategy()
        red = plan_gate.strategic_status(pulse, "CPL", hold=True)
        self.assertTrue(red["ok"])
        gates = {key: dict(status="pass", finding="同题范围内可判", evidence=["原件"])
                 for key in plan_strategy.GATES}
        gates["baseline_headroom"]["status"] = "unresolved"
        updated = self.review(red["trigger_sha256"], name="empirical-probe", decision="baseline_once")
        self.strategy["research"] = updated
        self.strategy["decision"].update(state="baseline_once", reason="仅判纯基线实证余量",
                                         gates=gates, review=updated,
                                         baseline=dict(item="check1", scope="4臂纯基线实证余量探针",
                                                       method="custom_learned_operator", cost_limit="<=0.35 GPUh",
                                                       stop="单项结果即停", evidence=["独立审查限定"]))
        self.write_strategy()
        self.assertIn("unused reservation", self.check()["reason"])
        for allowed_m in ("learning_probe", "minimal_learning_prototype", "baseline_empirical_probe"):
            self.strategy["decision"]["baseline"]["method"] = allowed_m
            self.write_strategy()
            self.assertTrue(self.check()["ok"])
        self.accept()
        self.assertTrue(self.check(item="check1", event=self.key)["ok"])

    def test_oracle_only_feasibility_cannot_promote_high_potential(self):
        self.write_plan()
        self.strategy["opportunities"]["opp"]["basis"] = "oracle_only"
        self.write_strategy()
        self.assertIn("oracle-only", self.check()["reason"])

    def test_first_r3_cannot_use_self_supplied_approval_and_resume_has_retry_limit(self):
        self.write_plan()
        self.strategy["signals"] = [dict(rule="R3", finding="拟用代理指标替代原目标", evidence=["原记录"])]
        self.strategy["decision"].update(state="resume", reason="放弃转向，维持原目标")
        self.write_strategy()
        report = plan_gate.strategic_status(pulse, "CPL")
        gates = {key: dict(status="pass", finding="核过本题边界", evidence=["原件"]) for key in plan_strategy.GATES}
        updated = self.review(report["trigger_sha256"], name="original-scope-only")
        self.strategy["decision"].update(gates=gates, review=updated)
        self.write_strategy()
        self.assertIn("formal direction decision", self.check()["reason"])
        evidence = self.review_dir / "user-original.md"
        quote = f"{self.subject['idea']} 已授权：{self.subject['original_endpoint']}；限 {self.subject['scope']}。"
        evidence.write_text(quote, encoding="utf-8")
        self.strategy["decision"]["authorization"] = dict(record=self.pointer(evidence), excerpt=quote)
        self.write_strategy()
        self.assertFalse(self.check()["ok"])
        self.strategy["decision"].pop("authorization")
        active = plan_strategy.signal_map([dict(rule="R1", finding="再次无胜", evidence=["原件"])])
        with self.assertRaisesRegex(ValueError, "two prior strategic resumes"):
            plan_strategy.authorize(self.repo, plan_gate.read_object, self.strategy, self.plan,
                                    {"check1": self.plan["tasks"][0]}, ["check1"], active, resume_count=2)
        history = plan_strategy.initial_history()
        subject_hash = plan_strategy.research_key(self.subject)
        history["resumes"][subject_hash] = 2
        row = dict(version="v123", kind="research", stage="confirmation", stage_complete=False,
                   endpoint=dict(net=0.3, interval=[0.1, 0.4], win_rate=0.35, guardrails=True, evidence=["原件"]),
                   proxy_improved=False, oracle_gain_pct=None, online_delta=None, evidence=["原件"])
        changed_mechanism = dict(self.subject, mechanism="另一机制", comparator="新的更强对照")
        self.assertEqual(plan_strategy.research_key(changed_mechanism), subject_hash)
        self.assertNotEqual(plan_strategy.fingerprint(changed_mechanism), plan_strategy.fingerprint(self.subject))
        plan_strategy.record_version(history, row, "real-stable-win", changed_mechanism)
        self.assertNotIn(subject_hash, history["resumes"])

    def test_late_hold_after_admission_invalidates_start_without_reusing_reservation(self):
        self.write_plan()
        self.accept()
        check = plan_gate.check
        active = plan_strategy.signal_map([dict(rule="R4", finding="实时退化", evidence=["原实测"])])

        def late_hold(*args, **kwargs):
            result = check(*args, **kwargs)
            plan_strategy.persist_holds(self.root, "CPL", active, None)
            return result

        with patch.object(plan_gate, "check", side_effect=late_hold):
            result = plan_gate.start(pulse, "CPL", item="check1", event=self.key)
        self.assertIn("during start reservation", result["reason"])
        self.assertTrue(plan_gate.start_path(pulse, self.key, "check1").is_file())

    def test_case_background_requires_new_bound_decision_and_can_quote_local_measurements(self):
        self.write_plan()
        initial = self.repo / self.strategy["research"]["response"]["path"]
        raw = plan_gate.read_object(initial.read_bytes())
        raw["response"] = raw["response"].replace("Decision: continue\n", "")
        self.write_json(initial, raw)
        evidence = self.review_dir / "costs.txt"
        evidence.write_text("Measured CPU seconds by independent group.", encoding="utf-8")
        blind = self.review_dir / "blind.md"
        blind.write_text("Original bounded case materials", encoding="utf-8")
        manifest = self.review_dir / "manifest.json"
        checked = self.pointer(evidence)
        self.write_json(manifest, {checked["path"]: checked["sha256"]})
        case = self.review_dir / "case.json"
        self.write_json(case, dict(original=self.subject["original_endpoint"],
                                  current=dict(metric=self.subject["target"], scope=self.subject["scope"],
                                               mechanism=self.subject["mechanism"], comparator=self.subject["comparator"]),
                                  manifest=self.pointer(manifest)["path"], sha256=self.pointer(manifest)["sha256"],
                                  blind=self.pointer(blind)["path"], blind_sha256=self.pointer(blind)["sha256"]))
        review = self.strategy["research"]
        review.update(response=self.pointer(initial), case=self.pointer(case), expires_at=None)
        self.write_strategy()
        self.assertIn("decision is missing", self.check()["reason"])
        supplement = self.review_dir / "reply.response.json"
        self.write_json(supplement, dict(raw, response=raw["response"].splitlines()[0] + "\nDecision: continue"))
        review.update(response=self.pointer(supplement), background=self.pointer(initial))
        review["dimensions"]["cost"]["sources"] = [checked]
        review["dimensions"]["mathematics"]["sources"] = []
        self.write_strategy()
        self.assertIn("mathematics requires a substantive excerpt and cited sources", self.check()["reason"])
        review["dimensions"]["mathematics"]["sources"] = [checked]
        self.write_strategy()
        self.assertTrue(self.check()["ok"])


if __name__ == "__main__":
    unittest.main()
