"""Targeted regression tests for the 6 PR #64 state-machine hardening fixes."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import general
from general_bridge import Bridge, ResourceCostMismatch, load_host
import general_local
from general_store import atomic, encoded, find_repo_root
import plan_strategy
import test_general


HERE = Path(__file__).resolve().parent
SOURCE = find_repo_root(HERE)


class _HarnessMixin:
    """Lightweight isolated controller+bridge fixture (does not re-run LocalFlowTests)."""

    def _init_fixture(self):
        self.host = load_host(SOURCE, prefer_deployed=False)
        self.assertTrue(Path(self.host.__file__).resolve().is_relative_to(SOURCE.resolve()))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name).resolve()
        self.m = self.repo / self.host.GENERAL_RUNTIME_DIR
        self.m.mkdir(parents=True)
        code_dir = self.repo / self.host.GENERAL_CONTROLLER_DIR
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / "general_local.py").touch()
        self.queue = self.repo / "queue"
        self.queue.mkdir()
        self.state_path = self.queue / self.host.STATE
        self.save(self.state_path, {"jobs": {}, "by_request_key": {}})
        q_patch = patch.object(self.host, "QUEUE_DIR", self.queue)
        q_patch.start()
        self.addCleanup(q_patch.stop)
        self.bridge = Bridge(
            self.repo,
            self.host,
            self.state_path,
            dict(self.host.DEFAULTS, repo=str(self.repo), workdir=str(self.repo)),
        )
        self.save(self.queue / "nv_lanes.json", {"lanes": [{"name": "NV77", "cid": "cid-nv77", "active": True, "owner": "idea-manager"}]})
        self.save(self.queue / "gpu_tasks.json", {"tasks": [], "next": 1})
        self.cfg = dict(self.bridge.config(), codex="fixture-no-codex")
        self.save(self.queue / self.host.CONFIG_FILE, self.cfg)

    @staticmethod
    def save(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded(obj))

    def _make_topic(self, topic="NV77-03", *, gpuh_budget=3.0):
        from datetime import datetime, timedelta, timezone

        exp = self.repo / "experiments" / f"{topic.lower().replace('-', '_')}_fixture"
        exp.mkdir(parents=True, exist_ok=True)
        rel_exp = exp.relative_to(self.repo).as_posix()
        subject = {
            "idea": topic, "hypothesis_id": "flow-original", "original_endpoint": "独立端点净收益",
            "target": "处理独立对象上的端到端量", "scope": "固定数据与原预算",
            "mechanism": "观察量中含有可外推信号", "comparator": "固定数值强基线",
        }
        scope = exp / "scope.json"
        self.save(scope, {
            "id": topic, "lane": "NV77",
            "brief": {"science_question": subject["original_endpoint"], "transfer_scope": subject["scope"],
                      "baseline": subject["comparator"], "mechanism": subject["mechanism"]},
            "plan": {"experiment": rel_exp, "axis": subject["target"], "cost_cap": gpuh_budget},
        })
        nov = exp / "novelty_audit_log.json"
        self.save(nov, {"entries": [{
            "idea_id": topic, "verdict": "YELLOW", "openreview_attribution_clean": True,
            "searchers": [{"name": "one", "queries": ["closest baseline"]}, {"name": "two", "queries": ["competitor"]}],
            "hits": [{"title": "A fixture comparison"}],
        }]})
        ev = exp / "original.txt"
        ev.write_text("Three disjoint groups and frozen observations.", encoding="utf-8")
        pack = {
            "schema_version": 1, "topic": topic, "direction": "NV77", "direction_session": "cid-nv77",
            "owner": "owner-nv77", "experiment_dir": rel_exp, "subject": subject,
            "budget": {"gpu_hours": gpuh_budget, "cpu_seconds": 3600}, "independent_review": None,
            "initial_request": "规划现有独立对象的强基线与首批机制检验",
            "scope": general.pointer(self.repo, scope), "novelty": general.pointer(self.repo, nov),
        }
        auth = self.queue / "general_authorizations" / f"{topic}.json"
        self.save(auth, {"status": "APPROVED", "issued_by": "idea-manager", "source": "fixture approval", **pack})
        pack["authorization"] = {
            "path": auth.relative_to(self.queue).as_posix(),
            "sha256": plan_strategy.digest(auth.read_bytes()),
        }
        pack["evidence"] = [general.pointer(self.repo, ev)]
        row = {"id": topic, "status": "L1_STAGED", "evidence_level": "L1_STAGED", "artifacts": [rel_exp]}

        now = datetime.now(timezone.utc).replace(microsecond=0)
        due = (now + timedelta(hours=2)).isoformat()
        cid = "12345678-1234-1234-1234-123456789abc"
        rdir = exp / "research"
        sess_p, resp_p = rdir / "session.json", rdir / "initial.response.json"
        self.save(sess_p, {"id": cid, "codex": "independent", "at": (now - timedelta(days=1)).isoformat()})
        answer = [f"Subject-SHA256: {plan_strategy.fingerprint(subject)}", "Decision: continue"]
        dims = {}
        for name in sorted(plan_strategy.DIMENSIONS):
            finding = f"{name}: compare matched groups, holdout, and total measurement costs for this topic."
            cite = f"https://example.org/fixture/{name}"
            dims[name] = {"excerpt": finding, "sources": [cite]}
            answer.extend((finding, cite))
        self.save(resp_p, {"conversation_id": cid, "status": "SUCCESS", "response": "\n".join(answer)})
        research = {
            "subject": subject,
            "research": {
                "response": general.pointer(self.repo, resp_p),
                "session": general.pointer(self.repo, sess_p),
                "case": None, "conversation_id": cid, "expires_at": due, "dimensions": dims,
            },
        }
        return exp, row, pack, research


class StateMachineHardeningTests(_HarnessMixin, unittest.TestCase):
    def setUp(self):
        self._init_fixture()

    # --- Fix 1: collect() cross-checks gpu_tasks.json and marks unknown cost + holds on discrepancy ---
    def test_1_collect_cross_checks_gpu_tasks_and_holds_unknown_cost(self):
        exp, row, pack, research = self._make_topic("NV77-03", gpuh_budget=3.0)
        ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row)
        ctrl.register(pack)
        area = ctrl.path("NV77-03")
        due = "2099-01-01T00:00:00+00:00"
        rk = "NV77-03-general-execution-0002-aaaaaaaaaa"
        att = "a1_11111111"
        workdir = exp / "gpt-work" / "NV77-03-general-execution-0002"
        workdir.mkdir(parents=True)
        art = workdir / "out.json"
        self.save(art, {"status": "completed", "wall_seconds": 1800.0})
        req_dir = area / "bridge" / rk
        att_dir = req_dir / "attempts" / att
        att_dir.mkdir(parents=True)
        token = "tok-secret-1"
        tok_sha = plan_strategy.digest(token.encode())
        packet = {"task": {"id": "p1"}, "event": "ev1", "budget": {"gpu_hours": 0.25, "cpu_seconds": 300}}
        pkt_path = req_dir / "packet.json"
        self.save(pkt_path, packet)
        pkt_sha = plan_strategy.digest(pkt_path.read_bytes())

        def setup_attempt(reported_gpuh, queue_tasks, *, slot_budget_gpu=0.25):
            # Clear prior holds if any
            holds_dir = area / "holds"
            if holds_dir.is_dir():
                for hp in holds_dir.rglob("*"):
                    if hp.is_file():
                        hp.unlink()
            st = json.loads((area / "state.json").read_bytes())
            st["spent"] = {"gpu_hours": 0.0, "cpu_seconds": 0.0}
            st["batch"] = {
                "event": "ev1",
                "items": {
                    "p1": {
                        "status": "started", "request": rk, "attempt": att,
                        "token_sha256": tok_sha, "workdir": workdir.relative_to(self.repo).as_posix(),
                        "contract": {"budget": {"gpu_hours": slot_budget_gpu, "cpu_seconds": 300}},
                    }
                },
            }
            st["requests"] = {
                rk: {
                    "id": rk, "role": "execution",
                    "request": (req_dir / "request.md").relative_to(self.repo).as_posix(),
                    "packet": {"path": pkt_path.relative_to(self.repo).as_posix(), "sha256": pkt_sha},
                }
            }
            self.save(area / "state.json", st)
            self.save(self.queue / "gpu_tasks.json", {"tasks": queue_tasks, "next": 10})
            self.save(self.state_path, {
                "jobs": {"m1": {"status": "done", "actual_gpuh": reported_gpuh, "note": ""}},
                "by_request_key": {rk: {"primary_mail": "m1", "status": "done", "actual_gpuh": reported_gpuh, "note": ""}},
            })
            returned = {
                "role": "execution", "packet_sha256": pkt_sha, "token": token,
                "outcome": "completed", "artifacts": [general.pointer(self.repo, art)],
                "cpu_seconds": 12.0, "findings": ["fixture result"],
            }
            host_reply = {"attempt_id": att, "gpuh": reported_gpuh, "verdict": "OK"}
            receipt = general.pointer(self.repo, art)
            return packet, returned, host_reply, receipt

        # (A) Queue records actual_gpuh=0.5, receipt self-reports 0.0 -> rejected, marked unknown (reconcile_needed),
        #     and MUST NOT write permanent strategic stop.json (so monitor ops_recover remains unblocked).
        summary_a = setup_attempt(0.0, [{
            "id": "T1", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": 0.5, "attempts": 1, "attempt_records": [],
        }])
        with patch.object(ctrl, "summary", return_value=summary_a):
            with self.assertRaises(ResourceCostMismatch):
                ctrl.collect("NV77-03")
        st_a = json.loads((area / "state.json").read_bytes())
        self.assertEqual(st_a["spent"]["gpu_hours"], 0.0)
        self.assertEqual(st_a["batch"]["items"]["p1"]["status"], "started")
        self.assertFalse(plan_strategy.stopped(area, "NV77-03"))
        bs_a = json.loads(self.state_path.read_bytes())
        self.assertIsNone(bs_a["by_request_key"][rk]["actual_gpuh"])
        self.assertEqual(bs_a["by_request_key"][rk]["status"], "reconcile_needed")

        # (B) Queue normal done row (actual_gpuh=None, vram_mib=4000, wall_s=1800) with reported gpuh=0 -> rejected!
        summary_b = setup_attempt(0.0, [{
            "id": "T2", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": None, "vram_mib": 4000, "attempts": 1,
            "attempt_records": [{"attempt": 1, "wall_s": 1800.0, "rc": 0}],
        }])
        with patch.object(ctrl, "summary", return_value=summary_b):
            with self.assertRaises(ResourceCostMismatch):
                ctrl.collect("NV77-03")
        self.assertFalse(plan_strategy.stopped(area, "NV77-03"))

        # (C) Queue normal done row with --local-json wall_seconds=1800 (0.5 GPUh) & receipt claims 0.05 -> rejected!
        summary_c = setup_attempt(0.05, [{
            "id": "T3", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": None, "vram_mib": 4000, "attempts": 1,
            "argv": ["--local-json", art.relative_to(self.repo).as_posix()],
            "attempt_records": [{"attempt": 1, "wall_s": 1850.0, "rc": 0}],
        }])
        with patch.object(ctrl, "summary", return_value=summary_c):
            with self.assertRaises(ResourceCostMismatch):
                ctrl.collect("NV77-03")

        # (D) Multi-retry task with long remote queue wait in attempt_records (4500s + 3600s) and actual execution
        #     wall_seconds=120s (0.0333 GPUh) reporting gpuh=0.035 MUST PASS (queue wait never counted as GPU time).
        art_short = workdir / "out_short.json"
        self.save(art_short, {"status": "completed", "wall_seconds": 120.0})
        summary_wait = setup_attempt(0.035, [{
            "id": "T3b", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": None, "vram_mib": 4000, "attempts": 2,
            "result_sha256": plan_strategy.digest(art_short.read_bytes()),
            "argv": ["--local-json", art_short.relative_to(self.repo).as_posix()],
            "attempt_records": [
                {"attempt": 1, "wall_s": 4500.0, "rc": 3, "resumed": True},
                {"attempt": 2, "wall_s": 3600.0, "rc": 0, "resumed": False},
            ],
        }], slot_budget_gpu=0.25)
        with patch.object(ctrl, "summary", return_value=summary_wait):
            res_wait = ctrl.collect("NV77-03")
        self.assertAlmostEqual(res_wait["spent"]["gpu_hours"], 0.035, places=6)
        self.assertFalse(plan_strategy.stopped(area, "NV77-03"))

        # (D2) R1: Multi-attempt row with actual_gpuh=None and NO harvest wall_seconds falls back to
        #      sum(prior_rec_walls)/3600 (1800s = 0.5 GPUh) so under-reporting tiny gpuh=0.001 is caught!
        summary_r1 = setup_attempt(0.001, [{
            "id": "T3c", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": None, "vram_mib": 4000, "attempts": 2,
            "argv": ["--local-json", "experiments/nv77_03_fixture/no_such_harvest.json"],
            "attempt_records": [
                {"attempt": 1, "wall_s": 1800.0, "rc": 1},
                {"attempt": 2, "wall_s": 60.0, "rc": 0},
            ],
        }], slot_budget_gpu=0.6)
        with patch.object(ctrl, "summary", return_value=summary_r1):
            with self.assertRaises(ResourceCostMismatch):
                ctrl.collect("NV77-03")
        self.assertFalse(plan_strategy.stopped(area, "NV77-03"))

        # (E) Honest receipt gpuh=0.5 matching queue actual_gpuh=0.5 succeeds and triggers budget overrun hold (budget=0.25)
        summary_d = setup_attempt(0.5, [{
            "id": "T4", "topic": "NV77-03", "argv_task": rk, "status": "done",
            "reconcile_needed": False, "actual_gpuh": 0.5, "attempts": 1, "attempt_records": [],
        }], slot_budget_gpu=0.25)
        with patch.object(ctrl, "summary", return_value=summary_d):
            res_d = ctrl.collect("NV77-03")
        self.assertAlmostEqual(res_d["spent"]["gpu_hours"], 0.5, places=6)
        self.assertTrue(plan_strategy.stopped(area, "NV77-03"))

    # --- Fix 2: Self-reported completed without independent research acceptance cannot reset breaker ---
    def test_2_self_reported_completed_without_research_acceptance_cannot_reset_breaker(self):
        exp, row, pack, _ = self._make_topic("NV77-04", gpuh_budget=3.0)
        ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row, local=True)
        ctrl.register(pack)
        area = ctrl.path("NV77-04")

        acc_not_run = area / "plans" / "acceptance" / "ev_spoof.json"
        self.save(acc_not_run, {"paths": {"p1": {"impact": "not_run", "failure_scope": "implementation"}}})
        acc_real = area / "plans" / "acceptance" / "ev_real.json"
        self.save(acc_real, {"paths": {"p1": {"impact": "changed", "failure_scope": "none"}}})

        spoof_entry = {
            "items": {"i1": {"request": "rk_spoof", "outcome": "completed", "cost": {"gpu_hours": 0.08, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "infrastructure"}]},
            "acceptance": general.pointer(self.repo, acc_not_run),
        }
        # Even if closeout claims research, acceptance with all not_run paths is still NOT verified science
        spoof_entry_2 = {
            "items": {"i1": {"request": "rk_spoof2", "outcome": "completed", "cost": {"gpu_hours": 0.08, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "research"}]},
            "acceptance": general.pointer(self.repo, acc_not_run),
        }
        real_entry = {
            "items": {"i1": {"request": "rk_real", "outcome": "completed", "cost": {"gpu_hours": 0.20, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v2", "kind": "research"}]},
            "acceptance": general.pointer(self.repo, acc_real),
        }
        infra_entry = {
            "items": {"i1": {"request": "rk_inf", "outcome": "infrastructure", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10},
                             "contract": {"budget": {"gpu_hours": 0.15, "cpu_seconds": 300}},
                             "artifacts": [], "findings": ["err1"]}},
            "closeout": {"versions": [{"version": "v0", "kind": "infrastructure"}]},
        }

        self.assertFalse(general_local._batch_has_verified_science(spoof_entry, controller=ctrl, area=area))
        self.assertFalse(general_local._batch_has_verified_science(spoof_entry_2, controller=ctrl, area=area))
        self.assertTrue(general_local._batch_has_verified_science(real_entry, controller=ctrl, area=area))

        st = json.loads((area / "state.json").read_bytes())
        st["spent"] = {"gpu_hours": 0.26, "cpu_seconds": 30.0}
        st["history"] = [infra_entry, spoof_entry, spoof_entry_2]
        batches, gpuh = general_local._trailing_engineering_streak(st, controller=ctrl, area=area)
        self.assertEqual(batches, 3)
        self.assertAlmostEqual(gpuh, 0.26, places=6)
        self.assertFalse(general_local.can_retry_engineering(ctrl, st))

        # After a genuinely accepted research batch, streak resets cleanly
        st["history"] = [infra_entry, spoof_entry, real_entry]
        batches2, gpuh2 = general_local._trailing_engineering_streak(st, controller=ctrl, area=area)
        self.assertEqual((batches2, gpuh2), (0, 0.0))

        # Legitimate completed auxiliary batch (baseline/Stage-0 calibration) ALSO resets streak & does NOT trip M3/S2
        acc_aux_ok = area / "plans" / "acceptance" / "ev_aux_ok.json"
        self.save(acc_aux_ok, {"paths": {"p1": {"impact": "not_run", "failure_scope": "none"}}})
        aux_entry = {
            "items": {"i1": {"request": "rk_aux", "outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_aux_ok),
        }
        aux_spoof = {
            "items": {"i1": {"request": "rk_aux_bad", "outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_not_run),  # failure_scope="implementation"
        }
        # R2 adversarial checks:
        # 1) Missing acceptance ref MUST NOT return True
        aux_no_acc = {
            "items": {"i1": {"request": "rk_aux_na", "outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
        }
        self.assertFalse(general_local._batch_has_verified_science(aux_no_acc, controller=ctrl, area=area))
        # 2) Mixed versions (auxiliary + infrastructure) MUST NOT reset breaker
        aux_mixed_ver = {
            "items": {"i1": {"request": "rk_aux_mv", "outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}, {"version": "v2", "kind": "infrastructure"}]},
            "acceptance": general.pointer(self.repo, acc_aux_ok),
        }
        self.assertFalse(general_local._batch_has_verified_science(aux_mixed_ver, controller=ctrl, area=area))
        # 3) Mixed paths where one clean path (failure_scope=none) coexists with an implementation failure MUST NOT pass
        acc_aux_mixed_paths = area / "plans" / "acceptance" / "ev_aux_mixed.json"
        self.save(acc_aux_mixed_paths, {"paths": {
            "p_clean": {"impact": "not_run", "failure_scope": "none"},
            "p_fail": {"impact": "not_run", "failure_scope": "implementation"},
        }})
        aux_mixed_paths = {
            "items": {"i1": {"request": "rk_aux_mp", "outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_aux_mixed_paths),
        }
        self.assertFalse(general_local._batch_has_verified_science(aux_mixed_paths, controller=ctrl, area=area))
        # 4) Mixed item outcomes (completed + infrastructure) in auxiliary batch MUST NOT pass
        aux_mixed_items = {
            "items": {
                "i1": {"request": "rk_aux_m1", "outcome": "completed", "cost": {"gpu_hours": 0.05, "cpu_seconds": 5}},
                "i2": {"request": "rk_aux_m2", "outcome": "infrastructure", "cost": {"gpu_hours": 0.05, "cpu_seconds": 5}},
            },
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_aux_ok),
        }
        self.assertFalse(general_local._batch_has_verified_science(aux_mixed_items, controller=ctrl, area=area))

        self.assertTrue(general_local._batch_has_verified_science(aux_entry, controller=ctrl, area=area))
        self.assertFalse(general_local._batch_has_verified_science(aux_spoof, controller=ctrl, area=area))
        st["history"] = [infra_entry, aux_entry]
        self.assertEqual(general_local._trailing_engineering_streak(st, controller=ctrl, area=area), (0, 0.0))
        self.assertEqual(general_local._engineering_sign_streak(st, controller=ctrl, area=area), (False, 0.0))

    # --- Fix 3: sign / execution_contracts enforces 0.15 single / 0.35 streak caps BEFORE signing ---
    def test_3_sign_enforces_single_and_streak_engineering_gpu_caps(self):
        exp, row, pack, _ = self._make_topic("NV77-05", gpuh_budget=5.0)
        ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row, local=True)
        ctrl.register(pack)
        area = ctrl.path("NV77-05")
        st = json.loads((area / "state.json").read_bytes())
        plan = {"stage": "probe"}
        tasks = {"i1": {"purpose": "probe"}}

        def make_contracts(gpuh):
            return {"i1": {"kind": "branch_run", "stage": "probe", "task_mode": "code_edit",
                           "budget": {"gpu_hours": gpuh, "cpu_seconds": 300}, "independent_review": None}}

        # Fresh topic (no prior engineering failure): signing 2.0 GPUh is allowed
        ctrl.execution_contracts("NV77-05", st, plan, tasks, ["i1"], make_contracts(2.0))

        # After 3 engineering failures totaling 0.34 GPUh:
        st["spent"] = {"gpu_hours": 0.34, "cpu_seconds": 30.0}
        st["history"] = [
            {"items": {"a": {"outcome": "infrastructure", "cost": {"gpu_hours": 0.12, "cpu_seconds": 10}}},
             "closeout": {"versions": [{"kind": "infrastructure"}]}},
            {"items": {"b": {"outcome": "infrastructure", "cost": {"gpu_hours": 0.12, "cpu_seconds": 10}}},
             "closeout": {"versions": [{"kind": "infrastructure"}]}},
            {"items": {"c": {"outcome": "infrastructure", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
             "closeout": {"versions": [{"kind": "infrastructure"}]}},
        ]
        # 2.0 GPUh rejected (exceeds 0.15 single cap)
        with self.assertRaisesRegex(ValueError, "single-batch circuit-breaker cap"):
            ctrl.execution_contracts("NV77-05", st, plan, tasks, ["i1"], make_contracts(2.0))
        # 0.05 GPUh rejected (0.34 + 0.05 = 0.39 > 0.35 streak cap)
        with self.assertRaisesRegex(ValueError, "streak circuit-breaker cap"):
            ctrl.execution_contracts("NV77-05", st, plan, tasks, ["i1"], make_contracts(0.05))
        # 0.01 GPUh allowed (<= 0.15 and 0.34 + 0.01 <= 0.35)
        ctrl.execution_contracts("NV77-05", st, plan, tasks, ["i1"], make_contracts(0.01))

        # After a legitimately completed auxiliary batch (with verified clean acceptance), signing an authorized
        # scientific GPU batch (>0.15 GPUh, e.g. 2.0 GPUh) MUST succeed (M3 regression guard).
        acc_aux_clean = area / "plans" / "acceptance" / "ev_aux_clean.json"
        self.save(acc_aux_clean, {"paths": {"p1": {"impact": "not_run", "failure_scope": "none"}}})
        st["history"].append({
            "items": {"aux": {"outcome": "completed", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_aux_clean),
        })
        ctrl.execution_contracts("NV77-05", st, plan, tasks, ["i1"], make_contracts(2.0))

        # NV601-03 regression: after an accepted infrastructure history batch under H1, a manager-approved
        # reopen_handoff (approval != None, ops_recovery == None, batch=None -> no reopened_batches entry) to H2
        # authorizes a fresh scientific plan (>0.15 GPUh, e.g. 0.98 GPUh) on its first plan.
        st_mgr = json.loads((area / "state.json").read_bytes())
        st_mgr["spent"] = {"gpu_hours": 0.02, "cpu_seconds": 100.0}
        st_mgr["local_handoff"] = "handoff_h2"
        st_mgr["requests"] = {
            "rk_h1_exec": {"id": "rk_h1_exec", "role": "execution", "local_handoff": "handoff_h1"},
            "rk_h2_exec": {"id": "rk_h2_exec", "role": "execution", "local_handoff": "handoff_h2"},
        }
        st_mgr["history"] = [
            {"items": {"s0": {"request": "rk_h1_exec", "outcome": "infrastructure",
                              "cost": {"gpu_hours": 0.02, "cpu_seconds": 100}}},
             "closeout": {"versions": []}},
        ]
        st_mgr["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_h2", "approval": {"path": "r.json", "sha256": "a" * 64},
             "ops_recovery": None},
        ]
        ctrl.execution_contracts("NV77-05", st_mgr, plan, tasks, ["i1"], make_contracts(0.98))

        # Contrast A: if H2 ITSELF fails with an infrastructure history batch, autonomous retry MUST re-engage 0.15 cap!
        st_mgr["history"].append(
            {"items": {"s1": {"request": "rk_h2_exec", "outcome": "infrastructure",
                              "cost": {"gpu_hours": 0.05, "cpu_seconds": 50}}},
             "closeout": {"versions": []}},
        )
        with self.assertRaisesRegex(ValueError, "single-batch circuit-breaker cap"):
            ctrl.execution_contracts("NV77-05", st_mgr, plan, tasks, ["i1"], make_contracts(0.98))

        # Contrast B: monitor ops_recovery (not manager approval) MUST NOT bypass the 0.15 cap!
        st_mgr["history"].pop()
        st_mgr["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_h2", "approval": None,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
        ]
        with self.assertRaisesRegex(ValueError, "single-batch circuit-breaker cap"):
            ctrl.execution_contracts("NV77-05", st_mgr, plan, tasks, ["i1"], make_contracts(0.98))

        # Contrast C (P0-5 mixed generation 1): earlier monitor archive at same history length followed by
        # manager-approved batchless reopen MUST lift the 0.15 cap for the newly authorized manager plan!
        st_mix1 = json.loads((area / "state.json").read_bytes())
        st_mix1["spent"] = {"gpu_hours": 0.05, "cpu_seconds": 100.0}
        st_mix1["local_handoff"] = "handoff_mgr_h3"
        st_mix1["requests"] = {"rk_h1": {"id": "rk_h1", "role": "execution", "local_handoff": "handoff_h1"}}
        st_mix1["history"] = [
            {"items": {"s0": {"request": "rk_h1", "outcome": "infrastructure",
                              "cost": {"gpu_hours": 0.02, "cpu_seconds": 50}}},
             "closeout": {"versions": []}},
        ]
        st_mix1["reopened_batches"] = [
            {"reopen_index": 1, "after_history_len": 1,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
        ]
        st_mix1["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_ops_h2", "approval": None,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
            {"index": 2, "new_handoff_sha256": "handoff_mgr_h3",
             "approval": {"path": "r.json", "sha256": "b" * 64}, "ops_recovery": None},
        ]
        ctrl.execution_contracts("NV77-05", st_mix1, plan, tasks, ["i1"], make_contracts(0.98))

        # Contrast D (P0-5 mixed generation 2): earlier manager archive at same history length followed by
        # monitor-only plan recovery MUST enforce BOTH 0.15 single and 0.35 streak caps!
        st_mix2 = json.loads((area / "state.json").read_bytes())
        st_mix2["spent"] = {"gpu_hours": 0.05, "cpu_seconds": 100.0}
        st_mix2["local_handoff"] = "handoff_ops_h3"
        st_mix2["requests"] = {"rk_h1": {"id": "rk_h1", "role": "execution", "local_handoff": "handoff_h1"}}
        st_mix2["history"] = [
            {"items": {"s0": {"request": "rk_h1", "outcome": "infrastructure",
                              "cost": {"gpu_hours": 0.02, "cpu_seconds": 50}}},
             "closeout": {"versions": []}},
        ]
        st_mix2["reopened_batches"] = [
            {"reopen_index": 1, "after_history_len": 1, "ops_recovery": None},
        ]
        st_mix2["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_mgr_h2",
             "approval": {"path": "r.json", "sha256": "c" * 64}, "ops_recovery": None},
            {"index": 2, "new_handoff_sha256": "handoff_ops_h3", "approval": None,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
        ]
        with self.assertRaisesRegex(ValueError, "single-batch circuit-breaker cap"):
            ctrl.execution_contracts("NV77-05", st_mix2, plan, tasks, ["i1"], make_contracts(0.98))

        # R2-M2 Regression A: fresh topic (history=[], reopened_batches=[]) whose readonly pending_plan crashed
        # and recovered via monitor ops-recover(mode='replan') has streak_batches==0 -> MUST allow >0.15 GPUh plan!
        st_plan_r0 = json.loads((area / "state.json").read_bytes())
        st_plan_r0["spent"] = {"gpu_hours": 0.0, "cpu_seconds": 0.0}
        st_plan_r0["local_handoff"] = "handoff_plan_ops_1"
        st_plan_r0["history"] = []
        st_plan_r0["reopened_batches"] = []
        st_plan_r0["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_plan_ops_1", "approval": None,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
        ]
        ctrl.execution_contracts("NV77-05", st_plan_r0, plan, tasks, ["i1"], make_contracts(0.98))

        # R2-M2 Regression B: after a verified science batch B1 on H1, readonly Stage-0b pending_plan crashed and
        # recovered via monitor ops-recover(mode='replan') to H2 -> streak_batches==0 -> MUST allow 1.5 GPUh plan!
        st_plan_r1 = json.loads((area / "state.json").read_bytes())
        st_plan_r1["spent"] = {"gpu_hours": 0.25, "cpu_seconds": 120.0}
        st_plan_r1["local_handoff"] = "handoff_plan_ops_2"
        st_plan_r1["requests"] = {"rk_b1": {"id": "rk_b1", "role": "execution", "local_handoff": "handoff_h1"}}
        st_plan_r1["history"] = [{
            "items": {"b1": {"request": "rk_b1", "outcome": "completed", "cost": {"gpu_hours": 0.25, "cpu_seconds": 120}}},
            "closeout": {"versions": [{"version": "v1", "kind": "auxiliary"}]},
            "acceptance": general.pointer(self.repo, acc_aux_clean),
        }]
        st_plan_r1["reopened_batches"] = []
        st_plan_r1["local_reopens"] = [
            {"index": 1, "new_handoff_sha256": "handoff_plan_ops_2", "approval": None,
             "ops_recovery": {"ops_recovery": True, "mode": "replan"}},
        ]
        ctrl.execution_contracts("NV77-05", st_plan_r1, plan, tasks, ["i1"], make_contracts(1.5))

    # --- Fix 4: ledger_cli TimeoutExpired in one topic does not stall remaining topics in _advance_local ---
    def test_4_ledger_timeout_in_one_topic_does_not_stall_other_topics(self):
        _, row1, pack1, res1 = self._make_topic("NV77-01")
        _, row2, pack2, res2 = self._make_topic("NV77-02")
        rows = {"NV77-01": row1, "NV77-02": row2}
        ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda _r, t: rows[t])
        ctrl.register(pack1)
        ctrl.register(pack2)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77", "AUTO_RESEARCH_DIRECTION_SESSION": "cid-nv77"}
        due = "2099-01-01T00:00:00+00:00"
        with patch.dict(os.environ, env):
            h1 = general_local.handoff(ctrl, "NV77-01", res1, due)
            general_local.handoff(ctrl, "NV77-02", res2, due)

        # Put NV77-01 pending_plan into Bridge status="done" so advance() enters sign() -> check_pack() -> check_ledger()
        self.save(self.state_path, {
            "jobs": {"local-" + h1["request"]: {"status": "done"}},
            "by_request_key": {h1["request"]: {"primary_mail": "local-" + h1["request"], "status": "done"}},
        })

        def flaky_ledger(_repo, topic):
            if topic == "NV77-01":
                raise subprocess.TimeoutExpired(["ledger_cli.py"], 20)
            return rows[topic]

        local_ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=flaky_ledger, local=True)
        spawned = []
        events = []
        with patch.object(self.host, "_local_controller", return_value=local_ctrl), \
             patch.object(self.host, "_launch_reserved", side_effect=lambda mid, att, sp, ev: (spawned.append(mid), 123)[1]):
            self.host._advance_local(self.cfg, lambda *a: None, events)

        self.assertTrue(any("LOCAL_WAIT NV77-01" in e and "timed out" in e for e in events), events)
        self.assertFalse((ctrl.path("NV77-01") / general_local.RESULT).exists())
        self.assertTrue(any("NV77-02" in mid for mid in spawned), spawned)

        # S1 + R3: Huge integer 10**400 must not crash number() / _is_finite_number() / verify_collected_gpu_cost() /
        #          _local_completion() with unhandled OverflowError, and OverflowError in one topic must not stall others.
        huge = 10 ** 400
        self.assertFalse(plan_strategy.number(huge))
        self.assertFalse(self.host._is_finite_number(huge))
        req_dir_r3 = ctrl.path("NV77-01") / "bridge" / h1["request"]
        att_r3 = req_dir_r3 / "attempts" / "a1_deadbeef"
        att_r3.mkdir(parents=True, exist_ok=True)
        fake_job_r3 = {
            "request": str(req_dir_r3 / "request.md"),
            "attempt_id": "a1_deadbeef",
            "resume_mode": True,
            "recovery_generation": 1,
            "contract": {"id": h1["request"], "allow_write": True, "evidence_digest": "e" * 64},
        }
        with patch.object(self.host, "_valid_attempt_reply", return_value={"gpuh": huge, "verdict": "OK"}):
            _, rep_r3, rec_r3 = self.host._local_completion(fake_job_r3)
        self.assertIsNone(rep_r3)
        self.assertIsNone(rec_r3)
        with self.assertRaises(ResourceCostMismatch):
            self.bridge.verify_collected_gpu_cost("NV77-01", h1["request"], huge)
        self.save(self.queue / "gpu_tasks.json", {"tasks": [{
            "id": "T_BIG", "topic": "NV77-01", "argv_task": h1["request"], "status": "done",
            "reconcile_needed": False, "actual_gpuh": huge, "attempts": 1, "attempt_records": [],
        }]})
        with self.assertRaises(ResourceCostMismatch):
            self.bridge.verify_collected_gpu_cost("NV77-01", h1["request"], 0.1)

        def overflow_ledger(_repo, topic):
            if topic == "NV77-01":
                raise OverflowError("simulated huge int overflow")
            return rows[topic]

        local_ctrl_ov = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=overflow_ledger, local=True)
        events_ov = []
        with patch.object(self.host, "_local_controller", return_value=local_ctrl_ov), \
             patch.object(self.host, "_launch_reserved", return_value=125):
            # Must not raise OverflowError out of _advance_local
            self.host._advance_local(self.cfg, lambda *a: None, events_ov)
        self.assertTrue((ctrl.path("NV77-01") / general_local.RESULT).is_file())

    # --- Fix 5: handoff() crash between state.json and codex_handoff.json recovers cleanly ---
    def test_5_handoff_half_write_recovers_via_host_tick_and_idempotent_retry(self):
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77", "AUTO_RESEARCH_DIRECTION_SESSION": "cid-nv77"}
        due = "2099-01-01T00:00:00+00:00"

        # (A) Crash after state.json, before codex_handoff.json -> host _advance_local discovers handoff_tx.json & heals
        _, row1, pack1, res1 = self._make_topic("NV77-06")
        ctrl1 = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row1)
        ctrl1.register(pack1)
        area1 = ctrl1.path("NV77-06")
        real_immutable = general_local.immutable

        def crash_on_handoff(path, data):
            if path == area1 / general_local.HANDOFF:
                raise OSError("simulated crash before codex_handoff.json")
            return real_immutable(path, data)

        with patch.dict(os.environ, env), patch.object(general_local, "immutable", side_effect=crash_on_handoff):
            with self.assertRaisesRegex(OSError, "simulated crash"):
                general_local.handoff(ctrl1, "NV77-06", res1, due)

        self.assertTrue((area1 / general_local.HANDOFF_TX).is_file())
        self.assertFalse((area1 / general_local.HANDOFF).exists())
        self.assertTrue(json.loads((area1 / "state.json").read_bytes()).get("local_handoff"))

        local1 = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row1, local=True)
        spawned, events = [], []
        with patch.object(self.host, "_local_controller", return_value=local1), \
             patch.object(self.host, "_launch_reserved", side_effect=lambda mid, att, sp, ev: (spawned.append(mid), 124)[1]):
            self.host._advance_local(self.cfg, lambda *a: None, events, only="NV77-06")

        self.assertTrue((area1 / general_local.HANDOFF).is_file())
        self.assertFalse((area1 / general_local.HANDOFF_TX).exists())
        self.assertTrue(any("NV77-06" in mid for mid in spawned), spawned)

        # (B) Same crash -> idempotent retry of handoff() heals and succeeds cleanly
        _, row2, pack2, res2 = self._make_topic("NV77-07")
        ctrl2 = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: row2)
        ctrl2.register(pack2)
        area2 = ctrl2.path("NV77-07")

        def crash_on_handoff2(path, data):
            if path == area2 / general_local.HANDOFF:
                raise OSError("simulated crash 2")
            return real_immutable(path, data)

        with patch.dict(os.environ, env), patch.object(general_local, "immutable", side_effect=crash_on_handoff2):
            with self.assertRaisesRegex(OSError, "simulated crash 2"):
                general_local.handoff(ctrl2, "NV77-07", res2, due)
        with patch.dict(os.environ, env):
            out = general_local.handoff(ctrl2, "NV77-07", res2, due)
        self.assertEqual(out["topic"], "NV77-07")
        self.assertTrue((area2 / general_local.HANDOFF).is_file())
        self.assertFalse((area2 / general_local.HANDOFF_TX).exists())

    # --- Fix 6: reconcile-harvest falls back to billed wall time when cpu_seconds is missing ---
    def test_6_reconcile_harvest_missing_cpu_seconds_falls_back_to_billed_wall(self):
        rk = "NV77-08-general-execution-0001-bbbbbbbbbb"
        hpath = self.repo / "experiments" / "nv77_08" / "harvest.json"
        hpath.parent.mkdir(parents=True)
        raw = json.dumps({"request": rk, "status": "infrastructure", "wall_seconds": 60.0}).encode("utf-8")
        hpath.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        qdata = {"tasks": [{
            "id": "T99", "status": "done", "argv_task": rk, "note": rk, "node": "4090-D",
            "argv": ["--local-json", hpath.relative_to(self.repo).as_posix()],
            "result_sha256": sha, "reconcile_needed": False, "attempts": 2,
            "attempt_records": [{"attempt": 1, "wall_s": 120.0}, {"attempt": 2, "wall_s": 70.0}],
        }]}
        bst = {
            "jobs": {"m1": {"status": "reconcile_needed", "attempt_id": "a1", "contract": {"id": rk}}},
            "by_request_key": {rk: {"primary_mail": "m1", "status": "reconcile_needed", "attempt_id": "a1"}},
        }
        _, _, proof = self.host._verify_harvest_actual_cost_candidate(bst, rk, self.repo, qdata)
        self.assertEqual(proof["billed_seconds"], 180.0)
        self.assertEqual(proof["cpu_seconds"], 180.0)
        self.assertEqual(proof["cpu_seconds_source"], "wall_clock_fallback")

        # When cpu_seconds IS reported, preserve the exact reported value
        raw2 = json.dumps({"request": rk, "status": "infrastructure", "wall_seconds": 60.0, "cpu_seconds": 15.5}).encode("utf-8")
        hpath.write_bytes(raw2)
        qdata["tasks"][0]["result_sha256"] = hashlib.sha256(raw2).hexdigest()
        _, _, proof2 = self.host._verify_harvest_actual_cost_candidate(bst, rk, self.repo, qdata)
        self.assertEqual(proof2["cpu_seconds"], 15.5)
        self.assertEqual(proof2["cpu_seconds_source"], "reported")

        # M1: failed task with NO local-json file MUST NOT crash with UnboundLocalError or leak prior task's cpu_seconds
        missing_path = self.repo / "experiments" / "nv77_08" / "missing_harvest.json"
        q_failed_only = {"tasks": [{
            "id": "T100", "status": "failed", "argv_task": rk, "note": rk, "node": "4090-D",
            "argv": ["--local-json", missing_path.relative_to(self.repo).as_posix()],
            "reconcile_needed": False, "attempts": 1,
            "attempt_records": [{"attempt": 1, "wall_s": 120.0, "rc": 1}],
        }]}
        _, _, proof_fail = self.host._verify_harvest_actual_cost_candidate(bst, rk, self.repo, q_failed_only)
        self.assertEqual(proof_fail["billed_seconds"], 120.0)
        self.assertEqual(proof_fail["cpu_seconds"], 120.0)
        self.assertEqual(proof_fail["cpu_seconds_source"], "wall_clock_fallback")

        # Multi-task: task 1 has reported cpu_seconds=15.5, task 2 is failed with no local-json (wall_s=120.0) ->
        # task 2 MUST use wall_clock_fallback=120.0 (total 135.5, source='mixed'), never leaking task 1's 15.5!
        q_two = {"tasks": [qdata["tasks"][0], q_failed_only["tasks"][0]]}
        _, _, proof_two = self.host._verify_harvest_actual_cost_candidate(bst, rk, self.repo, q_two)
        self.assertEqual(proof_two["tasks"][0]["cpu_seconds"], 15.5)
        self.assertEqual(proof_two["tasks"][1]["cpu_seconds"], 120.0)
        self.assertEqual(proof_two["cpu_seconds"], 135.5)
        self.assertEqual(proof_two["cpu_seconds_source"], "mixed")


if __name__ == "__main__":
    unittest.main()
