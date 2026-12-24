"""End-to-end tests for 2026-12-24 architecture simplification:
1. legacy_owners read-only historical authorization compatibility (zero-downtime manager merge).
2. can_retry_engineering: 4-batch limit, <=0.15 GPUh single, <0.35 GPUh streak, unchanged-script breaker.
3. review_kind split routing: engineering -> monitor (bypassing direction session lock), scientific -> direction.
4. monitor single-step ops_recover with strict permission, anti-bypass, and actual-cost booking.
5. readonly local transient auto-retry (max 2) without ever auto-retrying write/GPU execution.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import general_local
from test_general_local import LocalFlowTests


class TestArchitectureSimplification(LocalFlowTests):
    def _set_monitor_id(self, cid="mon-cid-0001"):
        (self.queue / "repo_manager_id.txt").write_text(cid, encoding="utf-8")
        return cid

    def test_legacy_owners_allows_historical_auth_but_blocks_retired_manager_new_approvals(self):
        self.setup_local()
        # Simulate original topic registered under retired 1-to-1 manager 'im-contactpre'
        (self.queue / "idea_manager_im_contactpre_id.txt").write_text("im-old-cid", encoding="utf-8")
        (self.queue / "idea_manager_im_jepawm_id.txt").write_text("im-new-cid", encoding="utf-8")
        lanes_path = self.queue / "nv_lanes.json"
        lanes = json.loads(lanes_path.read_text(encoding="utf-8"))
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["owner"] = "im-contactpre"
        self.save(lanes_path, lanes)

        # Rewrite initial authorization to be issued by 'im-contactpre' and match digest in registration/state
        auth_path = self.queue / "general_authorizations" / f"{self.topic}.json"
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        auth["issued_by"] = "im-contactpre"
        auth_raw = json.dumps(auth, ensure_ascii=False, indent=2).encode("utf-8")
        auth_path.write_bytes(auth_raw)
        auth_sha = general_local.digest(auth_raw)
        area = self.ctrl.path(self.topic)
        st = general_local.read_state(area)
        st["pack"]["authorization"]["sha256"] = auth_sha
        self.pack["authorization"]["sha256"] = auth_sha
        (area / "registration.json").write_bytes(general_local.encoded(st["pack"]))
        (area / "state.json").write_bytes(general_local.encoded(st))

        # Before adding legacy_owners, switching owner to im-jepawm & deleting im-contactpre id file MUST fail check_pack
        (self.queue / "idea_manager_im_contactpre_id.txt").unlink()
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["owner"] = "im-jepawm"
        self.save(lanes_path, lanes)
        with self.assertRaisesRegex(ValueError, "original manager authorization"):
            self.ctrl.check_pack(st["pack"], self.topic)

        # Adding legacy_owners=["im-contactpre"] unlocks historical check_pack seamlessly
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["legacy_owners"] = ["im-contactpre"]
        self.save(lanes_path, lanes)
        self.ctrl.check_pack(st["pack"], self.topic)

        # Retired 'im-contactpre' MUST still be rejected when issuing a NEW budget amendment
        reg_sha = general_local.digest((area / "registration.json").read_bytes())
        bad_amend = {
            "status": "APPROVED", "issued_by": "im-contactpre",
            "topic": self.topic, "owner": st["pack"]["owner"],
            "direction_session": self.pack["direction_session"],
            "generation": st["generation"], "registration_sha256": reg_sha,
            "scope_sha256": st["pack"]["scope"]["sha256"],
            "amendment_seq": 1, "previous_amendment_sha256": None,
            "previous_budget": st["pack"]["budget"],
            "new_budget": {"gpu_hours": 3.0, "cpu_seconds": 7200},
            "scope_cost_cap_amendment": {
                "status": "APPROVED",
                "scope_sha256": st["pack"]["scope"]["sha256"],
                "new_cost_cap": 3.0,
                "reason": "expand",
            },
            "source": "retired manager attempt", "evidence": "e1",
        }
        ba_dir = self.queue / "general_budget_amendments" / self.topic
        ba_dir.mkdir(parents=True, exist_ok=True)
        bad_p = ba_dir / "b01_retired.json"
        bad_raw = json.dumps(bad_amend, ensure_ascii=False, indent=2).encode("utf-8")
        bad_p.write_bytes(bad_raw)
        with self.assertRaisesRegex(ValueError, "budget amendment original"):
            self.ctrl.amend_budget(self.topic, {
                "path": f"general_budget_amendments/{self.topic}/b01_retired.json",
                "sha256": general_local.digest(bad_raw),
            })

        # New multi-lane manager 'im-jepawm' CAN execute amend_budget directly (no direction session env required!)
        good_amend = dict(bad_amend, issued_by="im-jepawm", source="multi-lane manager direct amend")
        good_p = ba_dir / "b01_newmgr.json"
        good_raw = json.dumps(good_amend, ensure_ascii=False, indent=2).encode("utf-8")
        good_p.write_bytes(good_raw)
        with patch.dict(os.environ, {}, clear=True):
            res = self.ctrl.amend_budget(self.topic, {
                "path": f"general_budget_amendments/{self.topic}/b01_newmgr.json",
                "sha256": general_local.digest(good_raw),
            })
        self.assertEqual(res["effective_budget"]["gpu_hours"], 3.0)

    def test_engineering_circuit_breakers_single_cap_streak_cap_and_unchanged_script(self):
        self.setup_local()
        area = self.ctrl.path(self.topic)
        st = general_local.read_state(area)
        st["pack"]["budget"] = {"gpu_hours": 2.0, "cpu_seconds": 7200}

        def make_hist_entry(req_id, gpuh, py_sha="aaa", finding="err1"):
            return {
                "items": {
                    "item1": {
                        "request": req_id,
                        "outcome": "infrastructure",
                        "cost": {"gpu_hours": gpuh, "cpu_seconds": 10.0},
                        "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}},
                        "artifacts": [{"path": f"experiments/demo/gpt-work/{req_id}/run.py", "sha256": py_sha}],
                        "findings": [f"{finding} 见 experiments/demo/gpt-work/{req_id}/log.txt"],
                    }
                }
            }

        # Seed gpu_tasks.json with terminal done rows for accounted paid infra failures
        self.save(self.queue / "gpu_tasks.json", {"tasks": [
            {"id": "T1", "status": "done", "topic": self.topic, "argv_task": "rk1", "actual_gpuh": 0.06, "reconcile_needed": False},
            {"id": "T2", "status": "done", "topic": self.topic, "argv_task": "rk2", "actual_gpuh": 0.06, "reconcile_needed": False},
            {"id": "T3", "status": "done", "topic": self.topic, "argv_task": "rk3", "actual_gpuh": 0.06, "reconcile_needed": False},
            {"id": "T4", "status": "done", "topic": self.topic, "argv_task": "rk4", "actual_gpuh": 0.06, "reconcile_needed": False},
        ]})

        # 1) Paid infra failure <= 0.15 GPUh with changed script -> ALLOWED for streak < 4 & < 0.35 GPUh
        st["spent"] = {"gpu_hours": 0.12, "cpu_seconds": 20.0}
        st["history"] = [
            make_hist_entry("rk1", 0.06, py_sha="sha_v1", finding="cupy missing"),
            make_hist_entry("rk2", 0.06, py_sha="sha_v2", finding="sftp timeout"),
        ]
        self.assertTrue(general_local.can_retry_engineering(self.local, st))

        # 2) Unchanged .py script across 2 consecutive paid failures -> TRIPPED
        st["history"] = [
            make_hist_entry("rk1", 0.05, py_sha="sha_same", finding="err A"),
            make_hist_entry("rk2", 0.05, py_sha="sha_same", finding="err B"),
        ]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

        # 3) Single batch > 0.15 GPUh -> TRIPPED
        st["history"] = [make_hist_entry("rk1", 0.16, py_sha="sha_v1")]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

        # 4) Streak cumulative >= 0.35 GPUh (3 * 0.12 = 0.36) -> TRIPPED
        st["spent"] = {"gpu_hours": 0.36, "cpu_seconds": 30.0}
        st["history"] = [
            make_hist_entry("rk1", 0.12, py_sha="s1"),
            make_hist_entry("rk2", 0.12, py_sha="s2"),
            make_hist_entry("rk3", 0.12, py_sha="s3"),
        ]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

        # 5) 4 consecutive engineering batches (even small GPUh) -> TRIPPED (max 4, no 5th)
        st["spent"] = {"gpu_hours": 0.04, "cpu_seconds": 40.0}
        st["history"] = [
            make_hist_entry("rk1", 0.01, py_sha="s1"),
            make_hist_entry("rk2", 0.01, py_sha="s2"),
            make_hist_entry("rk3", 0.01, py_sha="s3"),
            make_hist_entry("rk4", 0.01, py_sha="s4"),
        ]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

    def test_engineering_review_routes_to_monitor_and_ops_recover_restores_without_waking_direction(self):
        self.setup_local()
        mon_cid = self._set_monitor_id("mon-cid-999")
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()  # plan -> exec armed
        exec_mid = self.spawned[-1]

        # Force execution worker crash (rc=-9) -> reconcile_needed -> engineering review routed to monitor!
        def crash(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
            state = self.host._state()["jobs"][exec_mid]
            self.ctrl.start(self.topic, state["contract"]["id"], state["attempt_id"])
            return -9

        with patch.object(self.host, "_run_codex", crash):
            self.host.cmd_run(SimpleNamespace(mail=exec_mid))

        # Even if direction session rotated in nv_lanes.json, engineering delivery to monitor MUST NOT block
        lanes_path = self.queue / "nv_lanes.json"
        lanes = json.loads(lanes_path.read_text(encoding="utf-8"))
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = "rotated-dir-cid"
        self.save(lanes_path, lanes)

        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")

        # Verify mailbox routing: monitor received it, direction received NOTHING
        mon_mails = self.host.ar_mail.inbox("monitor", qdir=self.queue)
        dir_mails = self.host.ar_mail.inbox(self.pack["direction"], qdir=self.queue)
        self.assertEqual(len(mon_mails), 1)
        self.assertIn("[GPT工程运维]", mon_mails[0]["subject"])
        self.assertEqual(len(dir_mails), 0)

        # Guardrail 1: direction session CANNOT call ops-recover
        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_ROLE": "monitor",
            "ANTIGRAVITY_CONVERSATION_ID": "rotated-dir-cid",
        }):
            with self.assertRaisesRegex(ValueError, "cannot be invoked by the bound direction"):
                self.ctrl.ops_recover(self.topic, self.due, "illegal dir try", zero_side_effect_verified=True)

        # Guardrail 1b (R4-7): while direction cid is rotated and not yet rebound, ops_recover rejects early
        mon_env = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_ROLE": "monitor",
            "ANTIGRAVITY_CONVERSATION_ID": mon_cid,
        }
        with patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "active Antigravity direction session changed"):
                self.ctrl.ops_recover(self.topic, self.due, "before rebind", zero_side_effect_verified=True)

        # Restore direction cid to match bound session, then test Guardrail 2 (zero_side_effect_verified) & success
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = self.pack["direction_session"]
        self.save(lanes_path, lanes)
        with patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "zero-side-effect-verified"):
                self.ctrl.ops_recover(self.topic, self.due, "forgot zse", zero_side_effect_verified=False)

        # Success: monitor runs single-step ops-recover with verified 0-GPU state (zero direction/manager hops!)
        self.save(self.queue / "gpu_tasks.json", {"tasks": []})
        with patch.dict(os.environ, mon_env):
            res = self.ctrl.ops_recover(
                self.topic, self.due, "verified rc=-9 worker crash with 0 GPU submitted",
                zero_side_effect_verified=True,
            )
        self.assertTrue(res["ops_recovery"])
        self.assertEqual(res["reopen_index"], 1)
        self.assertFalse((self.ctrl.path(self.topic) / general_local.RESULT).exists())
        new_h = json.loads((self.ctrl.path(self.topic) / general_local.HANDOFF).read_text(encoding="utf-8"))
        self.assertEqual(new_h["research"], self.research)
        self.assertEqual(new_h["ops_recovery"]["issued_by"], "monitor")

    def test_ops_recover_rejects_scientific_review(self):
        self.setup_local()
        mon_cid = self._set_monitor_id("mon-cid-888")
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        self.model()
        self.model(blocked="物理建模协议冲突，需方向窗决定。")
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "scientific")
        # Scientific review goes to direction, NOT monitor
        self.assertEqual(len(self.host.ar_mail.inbox(self.pack["direction"], qdir=self.queue)), 1)
        self.assertEqual(len(self.host.ar_mail.inbox("monitor", qdir=self.queue)), 0)

        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_ROLE": "monitor",
            "ANTIGRAVITY_CONVERSATION_ID": mon_cid,
        }):
            with self.assertRaisesRegex(ValueError, "review_kind='scientific'"):
                self.ctrl.ops_recover(self.topic, self.due, "must fail", zero_side_effect_verified=True)

    def test_readonly_local_transient_auto_retries_twice_and_never_retries_write_execution(self):
        self.setup_local(local_readonly_retry_delay_s=0)
        self.handoff()
        self.host.tick(spawn=self.spawn)
        plan_mid = self.spawned[-1]
        att1 = self.host._state()["jobs"][plan_mid]["attempt_id"]

        # 1st transient rc=-1 on readonly plan -> local_retry (NOT reconcile_needed, NO review!)
        with patch.object(self.host, "_run_codex", return_value=-1):
            self.host.cmd_run(SimpleNamespace(mail=plan_mid, attempt=att1))
        st1 = self.host._state()["jobs"][plan_mid]
        self.assertEqual(st1["status"], "local_retry")
        self.assertEqual(st1["local_transient_retries"], 1)
        self.assertFalse((self.ctrl.path(self.topic) / general_local.RESULT).exists())

        # Next tick dispatches retry #1 with new attempt_id
        self.host.tick(spawn=self.spawn)
        att2 = self.host._state()["jobs"][plan_mid]["attempt_id"]
        self.assertNotEqual(att2, att1)
        self.assertEqual(self.host._state()["jobs"][plan_mid]["status"], "running")

        # 2nd transient rc=127 -> local_retry #2
        with patch.object(self.host, "_run_codex", return_value=127):
            self.host.cmd_run(SimpleNamespace(mail=plan_mid, attempt=att2))
        self.assertEqual(self.host._state()["jobs"][plan_mid]["status"], "local_retry")
        self.assertEqual(self.host._state()["jobs"][plan_mid]["local_transient_retries"], 2)

        # Next tick dispatches retry #2 -> succeeds cleanly!
        self.host.tick(spawn=self.spawn)
        self.model()  # plan succeeds on 3rd attempt -> arms execution
        exec_mid = self.spawned[-1]
        exec_att = self.host._state()["jobs"][exec_mid]["attempt_id"]
        self.assertTrue(self.host._state()["jobs"][exec_mid]["contract"]["allow_write"])

        # Write execution rc=-1 MUST NOT auto-retry -> immediate reconcile_needed + engineering review to monitor
        with patch.object(self.host, "_run_codex", return_value=-1):
            self.host.cmd_run(SimpleNamespace(mail=exec_mid, attempt=exec_att))
        self.assertEqual(self.host._state()["jobs"][exec_mid]["status"], "reconcile_needed")
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertEqual(self.terminal()["review_kind"], "engineering")

    def test_codex_audit_13_fixes_comprehensive_regression(self):
        """Regression suite covering all 13 findings from ARCH-SIMPLIFY-CHECK-20261224-an1."""
        self.setup_local(local_readonly_retry_delay_s=0)
        mon_cid = self._set_monitor_id("mon-cid-audit-13")

        # [Fatal #1] New register() MUST reject retired legacy_owners even when listed in legacy_owners
        (self.queue / "idea_manager_im_jepawm_id.txt").write_text("im-new", encoding="utf-8")
        lanes_path = self.queue / "nv_lanes.json"
        lanes = json.loads(lanes_path.read_text(encoding="utf-8"))
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["owner"] = "im-jepawm"
                row["legacy_owners"] = ["im-contactpre"]
        self.save(lanes_path, lanes)
        new_topic = "NV77-99"
        new_auth_p = self.queue / "general_authorizations" / f"{new_topic}.json"
        orig_auth = json.loads((self.queue / "general_authorizations" / f"{self.topic}.json").read_text(encoding="utf-8"))
        new_auth = dict(orig_auth, topic=new_topic, issued_by="im-contactpre",
                        subject=dict(orig_auth["subject"], idea=new_topic))
        new_auth_raw = json.dumps(new_auth, ensure_ascii=False, indent=2).encode("utf-8")
        new_auth_p.write_bytes(new_auth_raw)
        bad_pack = dict(
            self.pack,
            topic=new_topic,
            subject=dict(self.pack["subject"], idea=new_topic),
            authorization={"path": f"general_authorizations/{new_topic}.json", "sha256": general_local.digest(new_auth_raw)},
        )
        # Stub check_ledger/scope match so register reaches the authorization issuer check directly
        with patch.object(self.ctrl, "check_ledger", return_value=self.directory), \
             patch.object(self.ctrl, "check_direction", return_value=None):
            # Rewrite scope id in memory via check_pack(allow_legacy_owners=False) directly on current topic with retired issuer
            auth_cur = self.queue / "general_authorizations" / f"{self.topic}.json"
            orig_cur_bytes = auth_cur.read_bytes()
            cur_obj = json.loads(orig_cur_bytes.decode("utf-8"))
            retired_obj = dict(cur_obj, issued_by="im-contactpre")
            retired_raw = json.dumps(retired_obj, ensure_ascii=False, indent=2).encode("utf-8")
            auth_cur.write_bytes(retired_raw)
            retired_pack = dict(self.pack, authorization={"path": f"general_authorizations/{self.topic}.json",
                                                          "sha256": general_local.digest(retired_raw)})
            # Historical check allows legacy_owners, but fresh register (allow_legacy_owners=False) MUST reject!
            self.ctrl.check_pack(retired_pack, self.topic, allow_legacy_owners=True)
            with self.assertRaisesRegex(ValueError, "original manager authorization"):
                self.ctrl.check_pack(retired_pack, self.topic, allow_legacy_owners=False)
            auth_cur.write_bytes(orig_cur_bytes)
        # Restore lane owner back to default idea-manager for remaining tests
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row.pop("owner", None)
                row.pop("legacy_owners", None)
        self.save(lanes_path, lanes)

        # [Fatal #3 + Major #5 + Major #6 + Major #7] Queue mismatch, batch total >0.15, renamed-script/backslash repeat, reopened harvest streak
        area = self.ctrl.path(self.topic)
        st = general_local.read_state(area)
        st["pack"]["budget"] = {"gpu_hours": 2.0, "cpu_seconds": 7200}
        st["spent"] = {"gpu_hours": 0.18, "cpu_seconds": 30.0}
        # Major #5: two slots each 0.09 (batch total 0.18 > 0.15) -> False
        st["history"] = [{"items": {
            "a": {"request": "r1", "outcome": "infrastructure", "cost": {"gpu_hours": 0.09, "cpu_seconds": 5},
                  "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}}, "artifacts": [], "findings": ["e1"]},
            "b": {"request": "r2", "outcome": "infrastructure", "cost": {"gpu_hours": 0.09, "cpu_seconds": 5},
                  "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}}, "artifacts": [], "findings": ["e2"]},
        }}]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

        # Major #6: renamed script + renamed item key + Windows backslash findings -> True (circuit breaker trips!)
        prev_items = {"item_i": {"cost": {"gpu_hours": 0.05}, "artifacts": [{"path": "a/run.py", "sha256": "deadbeef"}], "findings": []}}
        last_items = {"item_j": {"cost": {"gpu_hours": 0.05}, "artifacts": [{"path": "b/new.py", "sha256": "deadbeef"}], "findings": []}}
        self.assertTrue(general_local._batch_unchanged_paid_repeat(prev_items, last_items))
        prev_nf = {"i": {"cost": {"gpu_hours": 0.05}, "artifacts": [], "findings": [r"err at gpt-work\rk1\x.log"]}}
        last_nf = {"j": {"cost": {"gpu_hours": 0.05}, "artifacts": [], "findings": [r"err at gpt-work/rk2/x.log"]}}
        self.assertTrue(general_local._batch_unchanged_paid_repeat(prev_nf, last_nf))

        # Fatal #3: queue has done 0.06 + failed 0.10 = 0.16 > accounted 0.06 -> MUST raise ValueError
        self.save(self.queue / "gpu_tasks.json", {"tasks": [
            {"id": "T1", "status": "done", "topic": self.topic, "argv_task": "rk_multi", "actual_gpuh": 0.06, "reconcile_needed": False},
            {"id": "T2", "status": "failed", "topic": self.topic, "argv_task": "rk_multi", "actual_gpuh": 0.10, "reconcile_needed": False},
        ]})
        st["spent"] = {"gpu_hours": 0.06, "cpu_seconds": 10.0}
        st["history"] = [{"items": {
            "x": {"request": "rk_multi", "outcome": "infrastructure", "cost": {"gpu_hours": 0.06, "cpu_seconds": 10},
                  "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}}, "artifacts": [], "findings": ["e1"]},
        }}]
        with self.assertRaisesRegex(ValueError, "exceeds accounted slot cost"):
            general_local.can_retry_engineering(self.local, st)

        # Major #7: harvest-reopened batch cost counts toward streak (>=0.35 trips can_retry_engineering)
        self.save(self.queue / "gpu_tasks.json", {"tasks": [
            {"id": "T1", "status": "done", "topic": self.topic, "argv_task": "rk_ok1", "actual_gpuh": 0.12, "reconcile_needed": False},
            {"id": "T2", "status": "done", "topic": self.topic, "argv_task": "rk_ok2", "actual_gpuh": 0.12, "reconcile_needed": False},
        ]})
        st["spent"] = {"gpu_hours": 0.36, "cpu_seconds": 30.0}
        st["history"] = [
            {"items": {"x": {"request": "rk_ok1", "outcome": "infrastructure", "cost": {"gpu_hours": 0.12, "cpu_seconds": 10},
                             "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}},
                             "artifacts": [{"path": "p1.py", "sha256": "s1"}], "findings": ["e1"]}}},
            {"items": {"x": {"request": "rk_ok2", "outcome": "infrastructure", "cost": {"gpu_hours": 0.12, "cpu_seconds": 10},
                             "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}},
                             "artifacts": [{"path": "p2.py", "sha256": "s2"}], "findings": ["e2"]}}},
        ]
        st["reopened_batches"] = [{"reopen_index": 1, "after_history_len": 1,
                                   "reconciled_actual_costs": {"rk_prev": {"actual_gpuh": 0.12}}}]
        self.assertFalse(general_local.can_retry_engineering(self.local, st))

        # [Major #10 + Fatal #2 + Fatal #4 + Major #11 + Major #13 + Major #9 + Major #12]
        self.handoff()
        self.host.tick(spawn=self.spawn)
        plan_mid = self.spawned[-1]
        plan_att = self.host._state()["jobs"][plan_mid]["attempt_id"]

        # Major #12: stale _finish with wrong expected_worker_pid or expected_attempt MUST be ignored!
        self.host._finish(plan_mid, -1, expected_attempt="wrong_attempt")
        self.assertEqual(self.host._state()["jobs"][plan_mid]["status"], "running")
        self.host._finish(plan_mid, -1, expected_attempt=plan_att, expected_worker_pid=999999)
        self.assertEqual(self.host._state()["jobs"][plan_mid]["status"], "running")

        # Advance through plan + COMPLETED execution -> readonly accept crashes 3x -> reconcile_needed!
        self.model()  # plan -> exec
        self.model(outcome="completed")  # exec completed with real scientific data! -> accept armed
        acc_mid = self.spawned[-1]
        st_j = self.host._state()
        st_j["jobs"][acc_mid]["local_transient_retries"] = 2
        self.save(self.state_path, st_j)
        acc_att = self.host._state()["jobs"][acc_mid]["attempt_id"]

        # Major #10: rotate direction cid BEFORE reconcile_needed triggers advance!
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = "rotated-before-result"
        self.save(lanes_path, lanes)
        with patch.object(self.host, "_run_codex", return_value=127):
            self.host.cmd_run(SimpleNamespace(mail=acc_mid, attempt=acc_att))
        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertEqual(len(self.host.ar_mail.inbox("monitor", qdir=self.queue)), 1)

        # Restore direction cid for ops_recover checks
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = self.pack["direction_session"]
        self.save(lanes_path, lanes)

        # Fatal #2: empty session or conflicting dual env vars MUST be rejected
        with patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_ROLE": "monitor"}, clear=True):
            with self.assertRaisesRegex(ValueError, "bound monitor session ID"):
                self.ctrl.ops_recover(self.topic, self.due, "missing cid")
        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION_SESSION": mon_cid,
            "ANTIGRAVITY_CONVERSATION_ID": self.pack["direction_session"],
        }, clear=True):
            with self.assertRaisesRegex(ValueError, "conflicting session environment variables"):
                self.ctrl.ops_recover(self.topic, self.due, "dual env conflict")

        # Major #13 (R3): ops_recover rejects reconcile_needed row with mismatched evidence_digest or missing job
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        b_orig = self.host._state()
        b_bad = json.loads(json.dumps(b_orig))
        b_bad["by_request_key"][b_orig["jobs"][acc_mid]["contract"]["id"]]["evidence_digest"] = "bad_digest"
        self.save(self.state_path, b_bad)
        with patch.dict(os.environ, mon_env, clear=True):
            with self.assertRaisesRegex(ValueError, "generation-bound reconcile_needed"):
                self.ctrl.ops_recover(self.topic, self.due, "bad digest row")
        self.save(self.state_path, b_orig)

        # Major #13: forged result with mismatched handoff_sha256 MUST be rejected
        res_path = area / general_local.RESULT
        orig_res_bytes = res_path.read_bytes()
        forged_res = json.loads(orig_res_bytes.decode("utf-8"))
        forged_res["handoff_sha256"] = "0" * 64
        res_path.write_bytes(general_local.encoded(forged_res))
        with patch.dict(os.environ, mon_env, clear=True):
            with self.assertRaisesRegex(ValueError, "does not match the current closed local handoff"):
                self.ctrl.ops_recover(self.topic, self.due, "forged result")
        res_path.write_bytes(orig_res_bytes)

        # Major #9 + Major #11: accept_only ops_recover preserves COMPLETED batch AND survives pre-tx crash idempotently!
        # Simulate pre-tx crash: fail once right when writing REOPEN_TX (after prepare_acceptance wrote immutable request.md)
        real_atomic = general_local.atomic
        crash_once = {"done": False}
        def crash_on_tx(path, content):
            if path.name == general_local.REOPEN_TX and not crash_once["done"]:
                crash_once["done"] = True
                raise OSError("simulated crash after request.md before reopen_tx.json")
            return real_atomic(path, content)
        with patch.dict(os.environ, mon_env, clear=True), patch.object(general_local, "atomic", side_effect=crash_on_tx):
            with self.assertRaisesRegex(OSError, "simulated crash"):
                self.ctrl.ops_recover(self.topic, self.due, "retry accept after rc=127")
        # Re-run ops_recover with same params -> MUST succeed byte-identically without immutable conflict!
        with patch.dict(os.environ, mon_env, clear=True):
            rec_res = self.ctrl.ops_recover(self.topic, self.due, "retry accept after rc=127")
        self.assertEqual(rec_res["mode"], "accept_only")
        cur_st = general_local.read_state(area)
        self.assertIsNotNone(cur_st["batch"])  # completed scientific batch preserved!
        self.assertIsNotNone(cur_st["pending_acceptance"])
        self.assertTrue(any(s.get("outcome") == "completed" for s in cur_st["batch"]["items"].values()))

        # [Major #8 (R3)] During local_retry, temporary direction rotation keeps local_retry (NOT reconcile_needed),
        # and past deadline closes BOTH codex_result.json AND Bridge dual indexes cleanly as expired!
        self.host.tick(spawn=self.spawn)
        acc2_mid = self.spawned[-1]
        acc2_att = self.host._state()["jobs"][acc2_mid]["attempt_id"]
        acc2_rid = self.host._state()["jobs"][acc2_mid]["contract"]["id"]
        with patch.object(self.host, "_run_codex", return_value=-1):
            self.host.cmd_run(SimpleNamespace(mail=acc2_mid, attempt=acc2_att))
        self.assertEqual(self.host._state()["jobs"][acc2_mid]["status"], "local_retry")
        # Rotate direction cid temporarily -> tick MUST keep status=local_retry (not abort to reconcile_needed)
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = "temp-rotated-during-local-retry"
        self.save(lanes_path, lanes)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.host._state()["jobs"][acc2_mid]["status"], "local_retry")
        for row in lanes["lanes"]:
            if row["name"] == self.pack["direction"]:
                row["cid"] = self.pack["direction_session"]
        self.save(lanes_path, lanes)
        # Push handoff due into the past WHILE not_before is STILL in the future (+10s backoff!) ->
        # tick MUST still close BOTH Bridge indexes and codex_result.json cleanly as expired!
        b_nb = self.host._state()
        b_nb["jobs"][acc2_mid]["not_before"] = self.host._now() + 600
        self.save(self.state_path, b_nb)
        h_path = area / general_local.HANDOFF
        h_obj = json.loads(h_path.read_text(encoding="utf-8"))
        h_obj["due"] = "2020-01-01T00:00:00Z"
        h_raw = general_local.encoded(h_obj)
        h_path.write_bytes(h_raw)
        cur_st = general_local.read_state(area)
        cur_st["local_handoff"] = general_local.digest(h_raw)
        (area / "state.json").write_bytes(general_local.encoded(cur_st))
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.terminal()["outcome"], "expired")
        self.assertEqual(self.host._state()["jobs"][acc2_mid]["status"], "expired")
        self.assertEqual(self.host._state()["by_request_key"][acc2_rid]["status"], "expired")

        # [R3 extra checks: 0.10+0.05 float tolerance, full backslash findings, 0-GPU ops_recover 4-batch breaker,
        #  _finish_local CAS never falls through to _release_slot when worker_pid changed, require_known_rks]
        # 1) 0.10 + 0.05 = 0.15000000000000002 MUST be allowed (<= 0.15 + eps)
        self.save(self.queue / "gpu_tasks.json", {"tasks": [
            {"id": "TF1", "status": "done", "topic": self.topic, "argv_task": "rk_f1", "actual_gpuh": 0.10, "reconcile_needed": False},
            {"id": "TF2", "status": "done", "topic": self.topic, "argv_task": "rk_f2", "actual_gpuh": 0.05, "reconcile_needed": False},
        ]})
        st_f = general_local.read_state(area)
        st_f["pack"]["budget"] = {"gpu_hours": 2.0, "cpu_seconds": 7200}
        st_f["spent"] = {"gpu_hours": 0.15, "cpu_seconds": 20.0}
        st_f["reopened_batches"] = []
        st_f["history"] = [{"items": {
            "a": {"request": "rk_f1", "outcome": "infrastructure", "cost": {"gpu_hours": 0.10, "cpu_seconds": 10},
                  "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}}, "artifacts": [], "findings": ["e1"]},
            "b": {"request": "rk_f2", "outcome": "infrastructure", "cost": {"gpu_hours": 0.05, "cpu_seconds": 10},
                  "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 600}}, "artifacts": [], "findings": ["e2"]},
        }}]
        self.assertTrue(general_local.can_retry_engineering(self.local, st_f))
        # 2) Full backslash path prefix + nested subdirs normalized identically
        p_win = {"i": {"cost": {"gpu_hours": 0.05}, "artifacts": [], "findings": [r"err experiments\demo\gpt-work\rk1\logs\x.log"]}}
        p_pos = {"j": {"cost": {"gpu_hours": 0.05}, "artifacts": [], "findings": ["err experiments/demo/gpt-work/rk2/logs/x.log"]}}
        self.assertTrue(general_local._batch_unchanged_paid_repeat(p_win, p_pos))
        # 3) 0-GPU ops_recover batches count toward 4-batch streak breaker
        st_f["reopened_batches"] = [
            {"reopen_index": k, "after_history_len": 0, "ops_recovery": {"ops_recovery": True}}
            for k in (1, 2, 3)
        ]
        self.assertFalse(general_local.can_retry_engineering(self.local, st_f))
        # 4) CAS worker_pid mismatch on _finish_local NEVER falls through to _release_slot
        b_cas = self.host._state()
        b_cas["jobs"]["local-cas-rk"] = {
            "request": str(area / "bridge" / "cas-rk" / "request.md"),
            "status": "running", "attempt_id": "a1_11111111", "worker_pid": 777, "pid": 777,
            "local_handoff": "h", "contract": {"id": "cas-rk", "topic": self.topic, "allow_write": False, "allow_gpu": False},
        }
        b_cas["by_request_key"]["cas-rk"] = {"primary_mail": "local-cas-rk", "status": "running", "attempt_id": "a1_11111111"}
        self.save(self.state_path, b_cas)
        stale_snapshot = dict(b_cas["jobs"]["local-cas-rk"], worker_pid=None, pid=-1)
        self.host._finish_local("local-cas-rk", stale_snapshot, -1, expected_worker_pid=None)
        self.assertEqual(self.host._state()["jobs"]["local-cas-rk"]["status"], "running")
        # 5) precheck_zero_cost_archived_requests with require_known_rks rejects missing Bridge key
        with self.assertRaisesRegex(ValueError, "Bridge record missing for started request"):
            self.host.precheck_zero_cost_archived_requests(
                ["missing_started_rk"], allow_unknown_without_reply=True, require_known_rks=["missing_started_rk"]
            )

        # [Fatal #4] Missing by_request_key for started execution slot MUST be rejected by ops_recover
        b_st = self.host._state()
        b_st["by_request_key"].pop("ghost_rk", None)
        cur_st = general_local.read_state(area)
        cur_st["pending_plan"] = None
        cur_st["pending_acceptance"] = None
        real_contract = {"id": "real_rk", "topic": self.topic, "evidence_digest": "ev_real",
                         "allow_write": True, "allow_gpu": True, "budget": {"gpu_hours": 0.5}}
        cur_st["requests"]["real_rk"] = {"id": "real_rk", "role": "execution", "contract": real_contract}
        cur_st["batch"]["items"] = {
            "g": {"status": "started", "request": "ghost_rk", "contract": {"budget": {"gpu_hours": 0.5}}},
            "ok": {"status": "started", "request": "real_rk", "contract": {"budget": {"gpu_hours": 0.5}}},
        }
        b_st["by_request_key"]["real_rk"] = {
            "primary_mail": "local-real_rk", "status": "reconcile_needed", "topic": self.topic,
            "local_handoff": cur_st["local_handoff"], "evidence_digest": "ev_real", "attempt_id": "a1_99999999",
        }
        b_st["jobs"]["local-real_rk"] = {
            "status": "reconcile_needed", "attempt_id": "a1_99999999",
            "local_handoff": cur_st["local_handoff"], "contract": real_contract,
        }
        self.save(self.state_path, b_st)
        (area / "state.json").write_bytes(general_local.encoded(cur_st))
        fake_res = {
            "schema_version": 1, "topic": self.topic, "outcome": "review", "review_kind": "engineering",
            "reason": "test", "handoff_sha256": cur_st["local_handoff"], "direction": self.pack["direction"],
            "direction_session": self.pack["direction_session"], "finished_at": "2026-12-24T13:00:00Z",
            "spent": cur_st["spent"], "accepted": None, "closeout": None,
            "pending_plan": None, "pending_acceptance": None, "batch": cur_st["batch"], "history": [],
        }
        res_path.write_bytes(general_local.encoded(fake_res))
        with patch.dict(os.environ, mon_env, clear=True):
            with self.assertRaisesRegex(ValueError, "Bridge record missing for started execution request ghost_rk"):
                self.ctrl.ops_recover(self.topic, self.due, "try ghost", zero_side_effect_verified=True)


if __name__ == "__main__":
    unittest.main()
