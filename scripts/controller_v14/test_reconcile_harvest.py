"""Regression tests for verified actual-cost harvest reconciliation & safe reopen-handoff."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import general_bridge as gb  # noqa: E402
from general_store import find_repo_root  # noqa: E402


def _load_host():
    repo = find_repo_root(HERE)
    host = gb.load_host(repo, prefer_deployed=False)
    assert Path(host.__file__).resolve().is_relative_to(repo.resolve()), host.__file__
    return host


class TestReconcileHarvestActualCost(unittest.TestCase):
    def setUp(self):
        self.host = _load_host()
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        root = Path(self.td.name).resolve()
        self.repo = root / "repo"
        self.qdir = root / "queue"
        self.repo.mkdir()
        self.qdir.mkdir()
        self.rk = "NV504-10-general-execution-0011-dfcaf872f5"
        self.mid = f"local-{self.rk}"
        self.harvest = self.repo / "experiments" / "nv504_10" / "harvest.json"
        self.harvest.parent.mkdir(parents=True)

    def _seed_state(self, *, harvest_obj, queue_status="done", queue_sha=None, pending=False, bridge_status="reconcile_needed"):
        raw = json.dumps(harvest_obj).encode("utf-8")
        self.harvest.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest() if queue_sha is None else queue_sha
        pend = self.harvest.with_name("harvest.json.pending")
        if pending:
            pend.write_text("{}", encoding="utf-8")
        elif pend.exists():
            pend.unlink()
        qtasks = {
            "version": 1,
            "next": 2,
            "tasks": [
                {
                    "id": "T0181",
                    "topic": "NV504-10",
                    "argv_task": self.rk,
                    "status": queue_status,
                    "node": "colab-g1",
                    "reconcile_needed": False,
                    "attempts": 1,
                    "result_sha256": sha,
                    "argv": ["--local-json", "experiments/nv504_10/harvest.json"],
                    "attempt_records": [{"attempt": 1, "wall_s": 4566.0, "rc": 0}],
                    "note": self.rk,
                }
            ],
        }
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks), encoding="utf-8")
        bstate = {
            "jobs": {
                self.mid: {
                    "status": bridge_status,
                    "pid": None,
                    "worker_pid": None,
                    "actual_gpuh": None,
                    "note": "rc=-10",
                }
            },
            "by_request_key": {
                self.rk: {
                    "primary_mail": self.mid,
                    "topic": "NV504-10",
                    "kind": "branch_run",
                    "budget_gpuh": 1.776,
                    "status": bridge_status,
                    "actual_gpuh": None,
                    "note": "rc=-10",
                }
            },
        }
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        return sha

    def test_dry_run_and_apply_settles_exact_actual_cost_and_unblocks_bridge_guard(self):
        sha = self._seed_state(
            harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 20.32, "cpu_seconds": 15.78}
        )
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir), \
             mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_1", 20.979)):
            # Before settlement, Bridge guard MUST reject the done row even with flag=True
            bridge = gb.Bridge(self.repo, host=self.host, state_path=self.qdir / self.host.STATE)
            with self.assertRaises(ValueError):
                bridge.ensure_gpu_available("NV504-10", self.rk, allow_verified_reconciled_harvest=True)

            dry = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertFalse(dry["applied"])
            self.assertAlmostEqual(dry["proof"]["actual_gpuh"], round(20.979 / 3600.0, 6), places=6)

            res = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True, note="unit test")
            self.assertTrue(res["applied"])
            st = json.loads((self.qdir / self.host.STATE).read_text(encoding="utf-8"))
            rk_row = st["by_request_key"][self.rk]
            self.assertEqual(rk_row["status"], "done")
            self.assertAlmostEqual(rk_row["actual_gpuh"], round(20.979 / 3600.0, 6), places=6)
            self.assertGreater(rk_row["actual_gpuh"], 0.0)
            self.assertNotIn("zero_side_effect_archived", rk_row)
            self.assertEqual(rk_row["reconciled_harvest"]["harvest_sha256"], sha)

            # After settlement, Bridge guard allows reopen past this verified done row,
            # while continuing to reject when allow_verified_reconciled_harvest=False.
            bridge.ensure_gpu_available("NV504-10", self.rk, allow_verified_reconciled_harvest=True)
            with self.assertRaises(ValueError):
                bridge.ensure_gpu_available("NV504-10", self.rk, allow_verified_reconciled_harvest=False)

    def test_rejects_completed_science_harvest_sha_mismatch_and_pending_reservation(self):
        # 1) Normal scientific harvest status="completed" must NEVER be bypassed
        self._seed_state(harvest_obj={"status": "completed", "request": self.rk, "wall_seconds": 100.0})
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as ctx1:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("infrastructure", str(ctx1.exception))

        # 2) SHA-256 mismatch must be rejected
        self._seed_state(
            harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 20.0},
            queue_sha="0" * 64,
        )
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as ctx2:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("sha256 mismatch", str(ctx2.exception))

        # 3) Active .pending reservation must be rejected
        self._seed_state(
            harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 20.0},
            pending=True,
        )
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as ctx3:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("active reservation", str(ctx3.exception))

    def test_blocks_zero_duration_nonfinite_cross_request_reuse_and_empty_queue(self):
        # 1) wall_seconds=0 with no positive remote/attempt duration MUST be rejected (no zero-cost bypass)
        self._seed_state(harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 0.0, "cpu_seconds": 0.0})
        qdata = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qdata["tasks"][0]["attempt_records"] = [{"attempt": 1, "wall_s": 0.0, "rc": 0}]
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir), \
             mock.patch.object(self.host, "_read_g1_remote_duration", return_value=(None, None)):
            with self.assertRaises(ValueError) as c_zero:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("zero-duration", str(c_zero.exception))

        # 2) Non-finite Inf wall_seconds or bool cpu_seconds MUST be rejected
        self._seed_state(harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 10.0, "cpu_seconds": True})
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as c_bool:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("cpu_seconds", str(c_bool.exception))

        # 3) Missing explicit request field in harvest JSON MUST be rejected
        self._seed_state(harvest_obj={"status": "infrastructure", "wall_seconds": 10.0, "cpu_seconds": 1.0})
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as c_req:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("explicitly bind request", str(c_req.exception))

        # 4) Cross-request duplicate task_id claim MUST be rejected
        self._seed_state(harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 20.0, "cpu_seconds": 5.0})
        bst = json.loads((self.qdir / self.host.STATE).read_text(encoding="utf-8"))
        bst["by_request_key"]["OTHER-RK"] = {"status": "done", "reconciled_harvest": {"request": "OTHER-RK", "task_ids": ["T0181"]}}
        (self.qdir / self.host.STATE).write_text(json.dumps(bst), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError) as c_dup:
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)
            self.assertIn("already reconciled by another request", str(c_dup.exception))

        # 5) Empty queue / deleted task row MUST fail ensure_gpu_available even after settlement (no empty-set bypass)
        self._seed_state(harvest_obj={"status": "infrastructure", "request": self.rk, "wall_seconds": 20.0, "cpu_seconds": 5.0})
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir), \
             mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_ok", 21.0)):
            res = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True)
            self.assertTrue(res["applied"])
            # Queue sync updated isolated qdir/gpu_tasks.json directly (never touched global repo queue)
            q_after = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
            self.assertTrue(q_after["tasks"][0]["harvest_reconciled"])
            self.assertAlmostEqual(q_after["tasks"][0]["actual_gpuh"], res["proof"]["actual_gpuh"], places=6)
            # Idempotent re-apply succeeds cleanly
            res2 = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True)
            self.assertTrue(res2["idempotent_queue_sync"])
            # Now empty gpu_tasks.json -> ensure_gpu_available MUST reject missing proof task_id
            (self.qdir / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 2, "tasks": []}), encoding="utf-8")
            bridge = gb.Bridge(self.repo, host=self.host, state_path=self.qdir / self.host.STATE)
            with self.assertRaises(ValueError) as c_empty:
                bridge.ensure_gpu_available("NV504-10", self.rk, allow_verified_reconciled_harvest=True)
            self.assertIn("incomplete or missing", str(c_empty.exception))

        # 6) Remote duration parser requires exact task + sha256 match on REMOTE_JOB_HARVESTED line
        (self.qdir / "gpu_task_logs").mkdir(exist_ok=True)
        (self.qdir / "gpu_task_logs" / "T0181.log").write_text(
            f"REMOTE_JOB_HARVESTED node=colab-g1 task=WRONG_TASK attempt=aaa job_id=wrong_job sha256={'a'*64}\n",
            encoding="utf-8",
        )
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            jid, dur = self.host._read_g1_remote_duration(self.repo, "T0181", self.rk, "a" * 64)
            self.assertIsNone(jid)
            self.assertIsNone(dur)

    def test_rejects_scientific_budget_statuses_and_missing_status_stage_fallback(self):
        for payload in (
            {"status": "unresolved_physics", "request": self.rk, "wall_seconds": 36.0, "cpu_seconds": 4.0},
            {"status": "cost_stop", "request": self.rk, "wall_seconds": 36.0, "cpu_seconds": 4.0},
            {"stage": "infrastructure", "request": self.rk, "wall_seconds": 36.0, "cpu_seconds": 4.0},
        ):
            self._seed_state(harvest_obj=payload)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir), \
                 mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_ok", 36.0)):
                with self.assertRaisesRegex(ValueError, "infrastructure/failure harvests"):
                    self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)


from test_general_local import LocalFlowTests  # noqa: E402


class TestReopenHandoffWithReconciledHarvest(LocalFlowTests):
    def test_e2e_reconcile_harvest_and_reopen_books_real_gpu_cost_without_zeroing(self):
        import os

        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()  # plan -> execution started
        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        # Simulate local execution worker crash (rc=-10) -> reconcile_needed
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, bstate)
        with mock.patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)

        # Remote T0181 already landed harvest.json (status=infrastructure, 20.32s / remote 20.979s)
        harvest_p = self.directory / "experiments" / "nv77" / "harvest.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "infrastructure",
            "request": exec_id,
            "wall_seconds": 20.320625,
            "cpu_seconds": 15.77688,
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        qdir = self.state_path.parent
        (qdir / "gpu_tasks.json").write_text(json.dumps({
            "version": 1,
            "next": 2,
            "tasks": [{
                "id": "T0181",
                "topic": self.topic,
                "argv_task": exec_id,
                "status": "done",
                "node": "colab-g1",
                "reconcile_needed": False,
                "attempts": 1,
                "result_sha256": sha,
                "argv": ["--local-json", str(harvest_p.relative_to(self.directory))],
                "attempt_records": [{"attempt": 1, "wall_s": 4500.0, "rc": 0}],
                "note": exec_id,
            }],
        }), encoding="utf-8")

        st = self.ctrl.status(self.topic)
        prev_gpu = float(st["spent"]["gpu_hours"])
        prev_cpu = float(st["spent"]["cpu_seconds"])
        rec = self._manager_recovery_record("exec-harvest-reconcile", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st["generation"], "request_sha256": st["requests"][exec_id]["request_sha256"],
            "direction_session": self.pack["direction_session"],
            "source": "manager recovery", "unavailable": "missing tier1_harness",
            "protocol_amendment": "add scripts/ to PYTHONPATH",
        })
        env_ctx = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }

        # Before host harvest-reconcile, reopen MUST fail
        with mock.patch.dict(os.environ, env_ctx):
            with self.assertRaises(ValueError):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)

        # Host settles verified actual cost (0.005827 GPUh), never zeroed
        with mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_t181", 20.979)):
            settled = self.host.reconcile_harvest_actual_cost(exec_id, self.directory, apply=True)
        self.assertTrue(settled["applied"])
        self.assertAlmostEqual(settled["proof"]["actual_gpuh"], 0.005827, places=6)

        # Now reopen_handoff succeeds, preserves non-zero actual_gpuh, and books real cost into state["spent"]
        with mock.patch.dict(os.environ, env_ctx):
            reopened = self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertEqual(reopened["topic"], self.topic)
        after_st = self.ctrl.status(self.topic)
        self.assertAlmostEqual(after_st["spent"]["gpu_hours"], round(prev_gpu + 0.005827, 6), places=6)
        self.assertAlmostEqual(after_st["spent"]["cpu_seconds"], round(prev_cpu + 15.77688, 6), places=5)
        after_bstate = self.host._state()["by_request_key"][exec_id]
        self.assertAlmostEqual(after_bstate["actual_gpuh"], 0.005827, places=6)
        self.assertNotIn("zero_side_effect_archived", after_bstate)

    def test_e2e_in_place_harvest_reconcile_and_ops_recover_preserves_completed_batch(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def three_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            t1 = dict(base_task, id="a01")
            t2 = dict(base_task, id="a02")
            t3 = dict(base_task, id="a03")
            ans["plan"]["tasks"] = [t1, t2, t3]
            ans["execution"] = {
                "a01": dict(base_exec),
                "a02": dict(base_exec, budget={"gpu_hours": 0.6, "cpu_seconds": 60}),
                "a03": dict(base_exec),
            }
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=three_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()  # plan -> signs 3-item batch & starts a01

        # Complete a01 cleanly -> advance auto-dispatches a02 (paid GPU arm within 0.6 GPUh contract)
        self.model(outcome="completed")
        self.host.tick(spawn=self.spawn)
        st_mid = self.ctrl.status(self.topic)
        self.assertEqual(st_mid["batch"]["items"]["a01"]["status"], "reported")
        self.assertEqual(st_mid["batch"]["items"]["a01"]["outcome"], "completed")
        self.assertEqual(st_mid["batch"]["items"]["a02"]["status"], "requested")
        self.assertEqual(st_mid["batch"]["items"]["a03"]["status"], "ready")

        # Claim a02 and crash worker -> reconcile_needed -> codex_result.json (review_kind=engineering)
        exec2_mid = self.spawned[-1]
        bstate = self.host._state()
        job2 = bstate["jobs"][exec2_mid]
        exec2_id = job2["contract"]["id"]
        self.ctrl.start(self.topic, exec2_id, job2["attempt_id"])
        job2.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, bstate)
        with mock.patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)

        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertIn(exec2_id, term["reason"])

        # Prepare remote harvest for a02 with real 0.493271 GPUh (exceeds 0.15 single-batch pure-eng cap)
        harvest_p = self.directory / "experiments" / "nv77" / "a02" / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "infrastructure",
            "request": exec2_id,
            "wall_seconds": 1775.777,
            "cpu_seconds": 12.5,
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        qdir = self.state_path.parent
        (qdir / "gpu_tasks.json").write_text(json.dumps({
            "version": 1,
            "next": 2,
            "tasks": [{
                "id": "T0214",
                "topic": self.topic,
                "argv_task": exec2_id,
                "status": "done",
                "node": "l40s-1",
                "reconcile_needed": False,
                "attempts": 1,
                "result_sha256": sha,
                "argv": ["--local-json", str(harvest_p.relative_to(self.directory))],
                "attempt_records": [{"attempt": 1, "wall_s": 1775.777, "rc": 0}],
                "note": exec2_id,
            }],
        }), encoding="utf-8")

        mon_cid = "mon-cid-nv501"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # Guard 1: before reconcile-harvest --apply, both reconcile(--harvest-reconciled) and ops_recover reject
        with self.assertRaises(ValueError):
            self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.ops_recover(self.topic, self.due, "too early")

        # Run host reconcile-harvest --apply (books 0.493271 GPUh proof in bridge state)
        settled = self.host.reconcile_harvest_actual_cost(exec2_id, self.directory, apply=True)
        self.assertTrue(settled["applied"])
        expected_gpuh = settled["proof"]["actual_gpuh"]
        self.assertAlmostEqual(expected_gpuh, 0.493271, places=5)

        # Guard 2: ops_recover still refuses to archive completed batch until a02 is settled in-place
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "settle the interrupted item in-place first"):
                self.ctrl.ops_recover(self.topic, self.due, "before in-place reconcile")

        # Guard 2b: pending reopen_tx.json blocks reconcile to protect crash journal hashes
        rtx = self.local.path(self.topic) / "reopen_tx.json"
        rtx.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "transaction journal"):
                self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        finally:
            rtx.unlink()

        # Step 1: G reconcile --harvest-reconciled settles a02 in-place, preserving a01 and a03
        prev_spent = dict(self.ctrl.status(self.topic)["spent"])
        rec_res = self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        self.assertAlmostEqual(rec_res["harvest_reconcile"]["actual_gpuh"], expected_gpuh, places=6)
        st_settled = self.ctrl.status(self.topic)
        self.assertEqual(st_settled["batch"]["items"]["a01"]["status"], "reported")
        self.assertEqual(st_settled["batch"]["items"]["a01"]["outcome"], "completed")
        self.assertEqual(st_settled["batch"]["items"]["a02"]["status"], "not_run")
        self.assertTrue(st_settled["batch"]["items"]["a02"]["harvest_reconciled"])
        self.assertEqual(st_settled["batch"]["items"]["a03"]["status"], "ready")
        self.assertAlmostEqual(
            st_settled["spent"]["gpu_hours"], round(prev_spent["gpu_hours"] + expected_gpuh, 6), places=6
        )
        self.assertAlmostEqual(
            st_settled["spent"]["cpu_seconds"], round(prev_spent["cpu_seconds"] + 12.5, 6), places=5
        )

        # Guard 3: double reconcile strictly rejected (no double billing)
        with self.assertRaises(ValueError):
            self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)

        # Step 2: monitor ops-recover preserves batch in-place (mode='in_place_batch') and clears codex_result.json
        with mock.patch.dict(os.environ, mon_env):
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "NV501-11 in-place recovery after a02 harvest")
        self.assertTrue(ops_res["ops_recovery"])
        self.assertEqual(ops_res["mode"], "in_place_batch")
        self.assertIsNone(ops_res["request"])
        self.assertFalse((self.local.path(self.topic) / "codex_result.json").exists())

        # Step 3: next host tick seamlessly dispatches a03 (never re-runs a01!)
        before_n = len(self.spawned)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), before_n + 1)
        st_resumed = self.ctrl.status(self.topic)
        self.assertEqual(st_resumed["batch"]["items"]["a01"]["status"], "reported")
        self.assertEqual(st_resumed["batch"]["items"]["a02"]["status"], "not_run")
        self.assertEqual(st_resumed["batch"]["items"]["a03"]["status"], "requested")

        # Complete a03 -> prepares acceptance with a01 + a03 artifacts & a02 harvest cost intact
        self.model(outcome="completed")
        st_acc = self.ctrl.status(self.topic)
        self.assertIsNotNone(st_acc["pending_acceptance"])
        self.assertAlmostEqual(
            st_acc["spent"]["gpu_hours"], round(prev_spent["gpu_hours"] + expected_gpuh, 6), places=6
        )

    def test_harvest_reconcile_overrun_persists_hold_and_blocks_in_place_ops_recover(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def two_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            ans["plan"]["tasks"] = [dict(base_task, id="a01"), dict(base_task, id="a02")]
            ans["execution"] = {
                "a01": dict(base_exec),
                "a02": dict(base_exec),  # 0-GPU contract!
            }
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=two_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()
        self.model(outcome="completed")
        self.host.tick(spawn=self.spawn)
        exec2_mid = self.spawned[-1]
        bstate = self.host._state()
        job2 = bstate["jobs"][exec2_mid]
        exec2_id = job2["contract"]["id"]
        self.ctrl.start(self.topic, exec2_id, job2["attempt_id"])
        job2.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, bstate)
        with mock.patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)

        harvest_p = self.directory / "experiments" / "nv77" / "a02_overrun" / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "infrastructure", "request": exec2_id, "wall_seconds": 360.0, "cpu_seconds": 5.0
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0299", "topic": self.topic, "argv_task": exec2_id, "status": "done",
                "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "result_sha256": sha,
                "argv": ["--local-json", str(harvest_p.relative_to(self.directory))],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 0}], "note": exec2_id,
            }],
        }), encoding="utf-8")

        settled = self.host.reconcile_harvest_actual_cost(exec2_id, self.directory, apply=True)
        self.assertTrue(settled["applied"])
        rec_res = self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        self.assertTrue(rec_res["harvest_reconcile"]["budget_overrun"])
        self.assertTrue(self.ctrl.strategy(self.topic)["stopped"])

        mon_cid = "mon-cid-overrun"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.ops_recover(self.topic, self.due, "must not bypass budget overrun")


if __name__ == "__main__":
    unittest.main()
