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
                    "codex_general": {"topic": "NV504-10", "request": self.rk, "attempt": "a1_11111111"},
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
                    "attempt_id": "a1_11111111",
                    "contract": {"isolated_workdir": "experiments/nv504_10"},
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
                    "attempt_id": "a1_11111111",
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

        # 3) Missing explicit request field in harvest JSON without codex_general binding MUST be rejected
        self._seed_state(harvest_obj={"status": "infrastructure", "wall_seconds": 10.0, "cpu_seconds": 1.0})
        qd_no_cg = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qd_no_cg["tasks"][0].pop("codex_general", None)
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qd_no_cg), encoding="utf-8")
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
            {"stage": "imports", "request": self.rk, "wall_seconds": 36.0},  # missing error
            {"stage": "imports", "error": "OSError: disk full", "results": {"acc": 0.9}, "request": self.rk},  # science payload
        ):
            self._seed_state(harvest_obj=payload)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir), \
                 mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_ok", 36.0)):
                with self.assertRaisesRegex(ValueError, "(infrastructure/failure harvests|refusing infrastructure archival)"):
                    self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)

        # Gap 3 negative cases (P0-3): unknown non-empty fields (accuracy=0.95), nested payload.metrics,
        # and explicit status="failed" with contradictory completed=True / scientific results MUST be rejected!
        for bad_infra in (
            {"request": self.rk, "stage": "setup", "error": "failed", "accuracy": 0.95, "wall_seconds": 30.0},
            {"request": self.rk, "stage": "setup", "error": "failed", "payload": {"metrics": {"acc": 0.9}}, "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "disk": ([{}] * 200) + [{"metrics": {"acc": 0.95}}], "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "completed": True, "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "results": {"ours": 0.92}, "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "probe_receipt": {"gate0_passed": False}, "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "gate0_passed": False, "wall_seconds": 30.0},
            {"request": self.rk, "status": "failed", "duel_passed": False, "wall_seconds": 30.0},
            {"request": self.rk, "status": "stop_frozen", "ours_sr": 0.12, "baseline_srs": {"b": 0.55}, "wall_seconds": 30.0},
        ):
            self._seed_state(harvest_obj=bad_infra)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                with self.assertRaises(ValueError):
                    self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False)

        # Gap 2 negative cases (P0-2): science mode MUST reject unsupported statuses ("error", "cost_stop"),
        # contradictory completed=False / error fields, non-int rc=False, and mismatched attempt_records[-1].attempt!
        for bad_sci in (
            {"request": self.rk, "status": "error", "completed": False, "error": "ImportError", "wall_seconds": 60.0},
            {"request": self.rk, "status": "cost_stop", "wall_seconds": 60.0},
            {"request": self.rk, "status": "completed", "completed": False, "wall_seconds": 60.0},
            {"request": self.rk, "status": "completed", "error": "OOM", "wall_seconds": 60.0},
        ):
            self._seed_state(harvest_obj=bad_sci)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                with self.assertRaises(ValueError):
                    self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)
        self._seed_state(harvest_obj={"request": self.rk, "status": "completed", "wall_seconds": 60.0})
        qdata_s = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qdata_s["tasks"][0]["attempt_records"] = [{"attempt": 1, "wall_s": 60.0, "rc": False}]
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata_s), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)
        qdata_s["tasks"][0]["attempts"] = 2
        qdata_s["tasks"][0]["attempt_records"] = [{"attempt": 1, "wall_s": 60.0, "rc": 0}]
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata_s), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)

        # P1-1: pre-existing 0.2500004 & 0.0010000000000000002 GPUh MUST NOT round down in science mode!
        for orig_ag in (0.2500004, 0.0010000000000000002):
            self._seed_state(harvest_obj={"request": self.rk, "status": "completed", "wall_seconds": 1.0})
            qdata_p1 = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
            qdata_p1["tasks"][0]["actual_gpuh"] = orig_ag
            (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata_p1), encoding="utf-8")
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                r_p1 = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)
                self.assertGreaterEqual(r_p1["proof"]["actual_gpuh"], orig_ag)
                self.assertEqual(r_p1["proof"]["actual_gpuh"], r_p1["proof"]["tasks"][0]["actual_gpuh"])

        # R2 P1: duplicate task_id and 1e308 overflow in actual_gpuh MUST be rejected cleanly!
        self._seed_state(harvest_obj={"request": self.rk, "status": "completed", "wall_seconds": 60.0})
        qdata_dup = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qdata_dup["tasks"].append(dict(qdata_dup["tasks"][0]))
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata_dup), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaisesRegex(ValueError, "duplicate queue task_id"):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)
        qdata_inf = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qdata_inf["tasks"] = [qdata_inf["tasks"][0]]
        qdata_inf["tasks"][0]["actual_gpuh"] = 1e308
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata_inf), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)

        # P1-2: worker_pid=0 rejected consistently by host harvest verification
        bstate_wp = json.loads((self.qdir / self.host.STATE).read_text(encoding="utf-8"))
        bstate_wp["jobs"][self.mid]["worker_pid"] = 0
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate_wp), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaisesRegex(ValueError, "worker_pid"):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=False, science=True)

        # Gap 3: explicit early-stage ("imports") + non-empty error + empty skeleton keys -> valid infrastructure harvest
        self._seed_state(harvest_obj={
            "request": self.rk, "stage": "imports", "completed": {}, "runs": {}, "forecasts": [],
            "error": "OSError: insufficient persistent checkpoint capacity",
        })
        qdata = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qdata["tasks"][0]["attempt_records"] = [{"attempt": 1, "wall_s": 62.328, "rc": 0}]
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qdata), encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            res = self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True)
            self.assertTrue(res["applied"])
            self.assertEqual(res["proof"]["harvest_status"], "infrastructure")
            self.assertEqual(res["proof"]["tasks"][0]["harvest_status_source"], "early_stage_error")
            self.assertAlmostEqual(res["proof"]["actual_gpuh"], round(62.328 / 3600.0, 6), places=6)

    def test_never_dispatched_cancelled_zero_attempt_allows_zero_cost_even_with_nonzero_estimates(self):
        # Gap 1: T0221 pattern (est_gpuh=2.28, vram_mib=20480, attempts=0, cancelled before dispatch)
        qtasks = {
            "version": 1,
            "next": 2,
            "tasks": [{
                "id": "T0221",
                "topic": "NV505-06",
                "argv_task": self.rk,
                "status": "cancelled",
                "node": "",
                "runner_pid": None,
                "started_at": None,
                "attempts": 0,
                "est_gpuh": 2.28425,
                "vram_mib": 20480,
                "actual_gpuh": 0.0,
                "reconcile_needed": False,
                "argv": ["--local-json", "experiments/nv504_10/missing_out.json"],
                "attempt_records": [],
                "history": [{"at": 1.0, "ev": "cancel", "by": "monitor", "confirmed_stopped": True}],
                "note": self.rk,
            }],
        }
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks), encoding="utf-8")
        bstate = {
            "jobs": {self.mid: {"status": "reconcile_needed", "sender": "codex-local", "local_handoff": "lh1",
                                "attempt_id": "a1", "contract": {"id": self.rk, "topic": "NV505-06", "allow_gpu": True,
                                "evidence_digest": "d1"}}},
            "by_request_key": {self.rk: {"primary_mail": self.mid, "topic": "NV505-06", "status": "reconcile_needed",
                                         "local_handoff": "lh1", "attempt_id": "a1", "evidence_digest": "d1"}},
        }
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        (self.qdir / self.host.CONFIG_FILE).write_text(json.dumps({"repo": str(self.repo)}), encoding="utf-8")
        bridge = gb.Bridge(self.repo, host=self.host, state_path=self.qdir / self.host.STATE)
        bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            self.host.precheck_zero_cost_archived_requests([self.rk], allow_unknown_without_reply=True)

        # Contrast 1: if disk output exists despite attempts=0, BOTH bridge and host MUST strictly reject!
        rogue_out = self.repo / "experiments/nv504_10/missing_out.json"
        rogue_out.parent.mkdir(parents=True, exist_ok=True)
        rogue_out.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                with self.assertRaises(ValueError):
                    self.host.precheck_zero_cost_archived_requests([self.rk], allow_unknown_without_reply=True)
        finally:
            rogue_out.unlink()

        # Contrast 2 (P0-4): zero-attempt row retaining runner_pid=0, remote_job_id or result_sha256 MUST be rejected!
        for bad_field, bad_val in (("runner_pid", 0), ("remote_job_id", "p10_job1"), ("result_sha256", "a" * 64)):
            q_bad = json.loads(json.dumps(qtasks))
            q_bad["tasks"][0][bad_field] = bad_val
            (self.qdir / "gpu_tasks.json").write_text(json.dumps(q_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                with self.assertRaises(ValueError):
                    self.host.precheck_zero_cost_archived_requests([self.rk], allow_unknown_without_reply=True)

        # Contrast 3 (P0-4): confirmed_never_entered_remote=True with contradictory dispatch history rejected!
        q_disp = json.loads(json.dumps(qtasks))
        q_disp["tasks"][0]["confirmed_never_entered_remote"] = True
        q_disp["tasks"][0]["history"].insert(0, {"at": 0.5, "ev": "dispatch", "node": "l40s-1"})
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(q_disp), encoding="utf-8")
        with self.assertRaises(ValueError):
            bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaises(ValueError):
                self.host.precheck_zero_cost_archived_requests([self.rk], allow_unknown_without_reply=True)

        # Contrast 4 (P1-2): huge integer 10**400 in actual_gpuh raises clean ValueError (not OverflowError)
        q_big = json.loads(json.dumps(qtasks))
        q_big["tasks"][0]["actual_gpuh"] = 10 ** 400
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(q_big), encoding="utf-8")
        with self.assertRaises(ValueError):
            bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)

        # Contrast 5: attempts=1 with non-zero est_gpuh MUST still be strictly rejected!
        qtasks["tasks"][0]["attempts"] = 1
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks), encoding="utf-8")
        with self.assertRaises(ValueError):
            bridge.ensure_gpu_available("NV505-06", self.rk, allow_verified_zero_cost_cancelled=True)

    def test_r2_m1_accounted_done_row_without_actual_gpuh_and_guards(self):
        # Real gpu_queue.py rc=0 completion leaves actual_gpuh=None on gpu_tasks.json while Bridge records actual_gpuh.
        raw = json.dumps({
            "status": "completed", "request": self.rk, "wall_seconds": 720.0, "cpu_seconds": 40.0,
        }).encode("utf-8")
        self.harvest.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        qtasks = {
            "version": 1, "next": 2,
            "tasks": [{
                "id": "T0301", "topic": "NV504-10", "argv_task": self.rk,
                "status": "done", "node": "l40s-1", "reconcile_needed": False,
                "attempts": 1, "result_sha256": sha,
                "argv": ["--local-json", "experiments/nv504_10/harvest.json"],
                "attempt_records": [{"attempt": 1, "wall_s": 7600.0, "rc": 0}],  # includes queue wait!
            }],
        }
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks), encoding="utf-8")
        bstate = {
            "jobs": {self.mid: {"status": "done", "actual_gpuh": 0.2}},
            "by_request_key": {self.rk: {"primary_mail": self.mid, "status": "done", "actual_gpuh": 0.2}},
        }
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        bridge = gb.Bridge(self.repo, host=self.host, state_path=self.qdir / self.host.STATE)
        # Positive: normal done row without actual_gpuh passes cleanly even when final wall_s includes 7600s wait!
        bridge.ensure_gpu_available("NV504-10", self.rk, required=True, accounted_gpu_hours=0.2)

        # Negative 1: under-reported cost (0.05 vs verified wall_seconds=720s=0.20h) rejected!
        bstate["by_request_key"][self.rk]["actual_gpuh"] = 0.05
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            bridge.ensure_gpu_available("NV504-10", self.rk, required=True, accounted_gpu_hours=0.05)

        # Negative 1b: short 30s final harvest CANNOT mask a 720s prior attempt (must require >= 750s)!
        raw_short = json.dumps({"status": "completed", "request": self.rk, "wall_seconds": 30.0}).encode("utf-8")
        self.harvest.write_bytes(raw_short)
        sha_short = hashlib.sha256(raw_short).hexdigest()
        qtasks_retry = json.loads((self.qdir / "gpu_tasks.json").read_text(encoding="utf-8"))
        qtasks_retry["tasks"][0]["attempts"] = 2
        qtasks_retry["tasks"][0]["result_sha256"] = sha_short
        qtasks_retry["tasks"][0]["attempt_records"] = [
            {"attempt": 1, "wall_s": 720.0, "rc": 1},
            {"attempt": 2, "wall_s": 5000.0, "rc": 0},
        ]
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks_retry), encoding="utf-8")
        bstate["by_request_key"][self.rk]["actual_gpuh"] = 0.01
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            bridge.ensure_gpu_available("NV504-10", self.rk, required=True, accounted_gpu_hours=0.01)
        # Restore original 1-attempt row
        self.harvest.write_bytes(raw)
        (self.qdir / "gpu_tasks.json").write_text(json.dumps(qtasks), encoding="utf-8")

        # Negative 2: active .pending reservation rejected even on done row!
        bstate["by_request_key"][self.rk]["actual_gpuh"] = 0.2
        (self.qdir / self.host.STATE).write_text(json.dumps(bstate), encoding="utf-8")
        pend = self.harvest.with_name("harvest.json.pending")
        pend.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "active reservation"):
                bridge.ensure_gpu_available("NV504-10", self.rk, required=True, accounted_gpu_hours=0.2)
        finally:
            pend.unlink()

    def test_r2_m3_science_reconcile_prechecks_workdir_start_and_identity_without_polluting_state(self):
        # 1) Path inside repo_root but OUTSIDE contract.isolated_workdir -> rejected BEFORE mutating state!
        self._seed_state(harvest_obj={"status": "completed", "request": self.rk, "attempt": "a1_11111111", "wall_seconds": 60.0})
        bs_p = self.qdir / self.host.STATE
        qt_p = self.qdir / "gpu_tasks.json"
        bs = json.loads(bs_p.read_text(encoding="utf-8"))
        bs["jobs"][self.mid]["contract"]["isolated_workdir"] = "experiments/nv504_10/other_slot"
        bs_p.write_text(json.dumps(bs), encoding="utf-8")
        bs_before, qt_before = bs_p.read_text(encoding="utf-8"), qt_p.read_text(encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaisesRegex(ValueError, "outside contract isolated_workdir"):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True, science=True)
        self.assertEqual(bs_p.read_text(encoding="utf-8"), bs_before)
        self.assertEqual(qt_p.read_text(encoding="utf-8"), qt_before)

        # 2) Explicit null request / null attempt OR omitted attempt without strict codex_general binding -> rejected!
        for bad_obj, strip_cg in (
            ({"status": "completed", "request": None, "attempt": "a1_11111111", "wall_seconds": 60.0}, False),
            ({"status": "completed", "request": self.rk, "attempt": None, "wall_seconds": 60.0}, False),
            ({"status": "completed", "request": self.rk, "wall_seconds": 60.0}, True),
        ):
            self._seed_state(harvest_obj=bad_obj)
            if strip_cg:
                qd = json.loads(qt_p.read_text(encoding="utf-8"))
                qd["tasks"][0].pop("codex_general", None)
                qt_p.write_text(json.dumps(qd), encoding="utf-8")
            bs_before, qt_before = bs_p.read_text(encoding="utf-8"), qt_p.read_text(encoding="utf-8")
            with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
                with self.assertRaises(ValueError):
                    self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True, science=True)
            self.assertEqual(bs_p.read_text(encoding="utf-8"), bs_before)
            self.assertEqual(qt_p.read_text(encoding="utf-8"), qt_before)

        # 3) Missing start.json on job["request"] (unstarted requested slot) -> rejected with zero state mutation!
        self._seed_state(harvest_obj={"status": "completed", "request": self.rk, "attempt": "a1_11111111", "wall_seconds": 60.0})
        req_dir = self.repo / "bridge_req_dir"
        req_dir.mkdir(exist_ok=True)
        req_file = req_dir / "request.md"
        req_file.write_text("# req", encoding="utf-8")
        bs = json.loads(bs_p.read_text(encoding="utf-8"))
        bs["jobs"][self.mid]["request"] = str(req_file)
        bs_p.write_text(json.dumps(bs), encoding="utf-8")
        bs_before, qt_before = bs_p.read_text(encoding="utf-8"), qt_p.read_text(encoding="utf-8")
        with mock.patch.object(self.host, "QUEUE_DIR", self.qdir):
            with self.assertRaisesRegex(ValueError, "start.json"):
                self.host.reconcile_harvest_actual_cost(self.rk, self.repo, apply=True, science=True)
        self.assertEqual(bs_p.read_text(encoding="utf-8"), bs_before)
        self.assertEqual(qt_p.read_text(encoding="utf-8"), qt_before)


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
        harvest_p = self.repo / "experiments" / "nv77" / "harvest.json"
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
                "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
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
            settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True)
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
            t1 = dict(base_task, id="reconcile")
            t2 = dict(base_task, id="z02")
            t3 = dict(base_task, id="z03")
            ans["plan"]["tasks"] = [t1, t2, t3]
            ans["execution"] = {
                "reconcile": dict(base_exec),
                "z02": dict(base_exec, budget={"gpu_hours": 0.6, "cpu_seconds": 60}),
                "z03": dict(base_exec),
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
        self.assertEqual(st_mid["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertEqual(st_mid["batch"]["items"]["reconcile"]["outcome"], "completed")
        self.assertEqual(st_mid["batch"]["items"]["z02"]["status"], "requested")
        self.assertEqual(st_mid["batch"]["items"]["z03"]["status"], "ready")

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
        harvest_p = self.repo / "experiments" / "nv77" / "a02" / "measurement.json"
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
                "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 1775.777, "rc": 0}],
                "note": exec2_id,
            }],
        }), encoding="utf-8")

        mon_cid = "mon-cid-nv501"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # Guard 1: before reconcile-harvest --apply, both reconcile(--harvest-reconciled) and ops_recover reject
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
            with self.assertRaises(ValueError):
                self.ctrl.ops_recover(self.topic, self.due, "too early")

        # Run host reconcile-harvest --apply (books 0.493271 GPUh proof in bridge state)
        settled = self.host.reconcile_harvest_actual_cost(exec2_id, self.repo, apply=True)
        self.assertTrue(settled["applied"])
        expected_gpuh = settled["proof"]["actual_gpuh"]
        self.assertAlmostEqual(expected_gpuh, 0.493271, places=5)

        # Guard 2: ops_recover still refuses to archive completed batch until a02 is settled in-place
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "settle the interrupted item in-place first"):
                self.ctrl.ops_recover(self.topic, self.due, "before in-place reconcile")

        # Guard 2a (M4): non-monitor caller MUST be rejected on reconcile --harvest-reconciled
        with self.assertRaisesRegex(ValueError, "AUTO_RESEARCH_MODE|repo_manager|session"):
            self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)

        # Guard 2b: pending reopen_tx.json blocks reconcile to protect crash journal hashes
        rtx = self.local.path(self.topic) / "reopen_tx.json"
        rtx.write_text("{}", encoding="utf-8")
        try:
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "transaction journal"):
                    self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        finally:
            rtx.unlink()

        # Step 1: G reconcile --harvest-reconciled settles a02 in-place, preserving a01 and a03
        prev_spent = dict(self.ctrl.status(self.topic)["spent"])
        with mock.patch.dict(os.environ, mon_env):
            rec_res = self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        self.assertAlmostEqual(rec_res["harvest_reconcile"]["actual_gpuh"], expected_gpuh, places=6)
        st_settled = self.ctrl.status(self.topic)
        self.assertEqual(st_settled["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertEqual(st_settled["batch"]["items"]["reconcile"]["outcome"], "completed")
        self.assertEqual(st_settled["batch"]["items"]["z02"]["status"], "not_run")
        self.assertTrue(st_settled["batch"]["items"]["z02"]["harvest_reconciled"])
        self.assertEqual(st_settled["batch"]["items"]["z03"]["status"], "ready")
        self.assertAlmostEqual(
            st_settled["spent"]["gpu_hours"], round(prev_spent["gpu_hours"] + expected_gpuh, 6), places=6
        )
        self.assertAlmostEqual(
            st_settled["spent"]["cpu_seconds"], round(prev_spent["cpu_seconds"] + 12.5, 6), places=5
        )

        # Guard 3: double reconcile strictly rejected (no double billing)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)

        # Guard 3b (M3): preserve_batch=True MUST still check gpu_tasks.json for active/unreconciled topic rows
        q_path = self.state_path.parent / "gpu_tasks.json"
        q_orig_raw = q_path.read_text(encoding="utf-8")
        q_dirty = json.loads(q_orig_raw)
        q_dirty["tasks"].append({
            "id": "T0999", "topic": self.topic, "argv_task": "rogue-active", "status": "running",
            "node": "4090-D", "reconcile_needed": False, "attempts": 1, "argv": ["--local-json", "x.json"],
        })
        q_path.write_text(json.dumps(q_dirty), encoding="utf-8")
        try:
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "active or unreconciled topic work"):
                    self.ctrl.ops_recover(self.topic, self.due, "must fail with active gpu row")
        finally:
            q_path.write_text(q_orig_raw, encoding="utf-8")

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
        self.assertEqual(st_resumed["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertEqual(st_resumed["batch"]["items"]["z02"]["status"], "not_run")
        self.assertEqual(st_resumed["batch"]["items"]["z03"]["status"], "requested")

        # Complete a03 -> prepares acceptance with a01 + a03 artifacts & a02 harvest cost intact
        self.model(outcome="completed")
        st_acc = self.ctrl.status(self.topic)
        self.assertIsNotNone(st_acc["pending_acceptance"])
        self.assertAlmostEqual(
            st_acc["spent"]["gpu_hours"], round(prev_spent["gpu_hours"] + expected_gpuh, 6), places=6
        )

        # Step 4 (M2 regression): simulate readonly accept crash exhausting retries on H2 -> Case A accept_only_recovery
        # MUST succeed even though a02's harvest_reconciled request belongs to prior H1 handoff generation!
        self.host.tick(spawn=self.spawn)
        acc_mid = self.spawned[-1]
        bstate_acc = self.host._state()
        acc_job = bstate_acc["jobs"][acc_mid]
        acc_rk = acc_job["contract"]["id"]
        acc_job.update(status="reconcile_needed", pid=None, worker_pid=None, note="accept crashed after retries")
        bstate_acc["by_request_key"][acc_rk].update(status="reconcile_needed", note="accept crashed after retries")
        self.save(self.state_path, bstate_acc)
        self.host.tick(spawn=self.spawn)
        acc_term = self.terminal()
        self.assertEqual(acc_term["outcome"], "review")
        self.assertEqual(acc_term["review_kind"], "engineering")
        with mock.patch.dict(os.environ, mon_env):
            acc_rec = self.ctrl.ops_recover(self.topic, self.due, "M2 accept-only recovery after prior in_place_batch")
        self.assertEqual(acc_rec["mode"], "accept_only")
        self.assertIsNotNone(acc_rec["request"])
        self.host.tick(spawn=self.spawn)
        self.model(decision="stop")
        self.host.tick(spawn=self.spawn)
        final_term = self.terminal()
        self.assertEqual(final_term["outcome"], "completed")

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

        harvest_p = self.repo / "experiments" / "nv77" / "a02_overrun" / "measurement.json"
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
                "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 0}], "note": exec2_id,
            }],
        }), encoding="utf-8")

        mon_cid = "mon-cid-overrun"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        settled = self.host.reconcile_harvest_actual_cost(exec2_id, self.repo, apply=True)
        self.assertTrue(settled["applied"])
        with mock.patch.dict(os.environ, mon_env):
            rec_res = self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
        self.assertTrue(rec_res["harvest_reconcile"]["budget_overrun"])
        self.assertTrue(self.ctrl.strategy(self.topic)["stopped"])

        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.ops_recover(self.topic, self.due, "must not bypass budget overrun")

    def test_e2e_science_harvest_collect_and_ops_recover_routes_directly_to_readonly_accept(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()  # plan -> signs 1-item paid batch & spawns execution

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        claimed = self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        # Simulate local worker crash while remote L40S job completed cleanly
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, bstate)
        with mock.patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)

        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")

        # Write real completed science harvest inside slot["workdir"]
        harvest_p = self.repo / claimed["workdir"] / "science_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "completed",
            "request": exec_id,
            "attempt": job["attempt_id"],
            "wall_seconds": 720.0,
            "cpu_seconds": 45.0,
            "results": {"ours": 0.85, "baseline": 0.62},
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0220", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": job["attempt_id"]},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha, "actual_gpuh": 0.25,  # pre-existing higher queue cost -> must preserve >= 0.25
                "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 7600.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")

        # Infra mode MUST reject completed science harvest
        with self.assertRaises(ValueError):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # Science mode verifies & books conservative max(720s=0.20h, pre-existing 0.25h) = 0.25 GPUh
        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertTrue(settled["applied"])
        self.assertTrue(settled["science"])
        self.assertAlmostEqual(settled["proof"]["actual_gpuh"], 0.25, places=6)

        mon_cid = "mon-cid-science"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # Non-monitor caller MUST be rejected on collect-harvest (M4)
        with self.assertRaisesRegex(ValueError, "AUTO_RESEARCH_MODE|repo_manager|session"):
            self.ctrl.collect_harvest(self.topic, exec_id)

        # G collect-harvest turns slot into reported/completed with immutable harvest-receipt.json
        with mock.patch.dict(os.environ, mon_env):
            col = self.ctrl.collect_harvest(self.topic, exec_id)
        self.assertEqual(col["outcome"], "completed")
        self.assertAlmostEqual(col["spent"]["gpu_hours"], 0.25, places=6)
        self.assertAlmostEqual(col["spent"]["cpu_seconds"], 45.0, places=5)
        st_col = self.ctrl.status(self.topic)
        self.assertEqual(st_col["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertTrue(st_col["batch"]["items"]["reconcile"]["science_harvest_collected"])

        # Double collect-harvest strictly rejected
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.collect_harvest(self.topic, exec_id)

        # Monitor ops-recover preserves batch intact (mode='science_harvest_accept') & directly arms read-only accept
        with mock.patch.dict(os.environ, mon_env):
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "route done/rc=0 science harvest to readonly accept")
        self.assertEqual(ops_res["mode"], "science_harvest_accept")
        self.assertIsNotNone(ops_res["request"])
        self.assertFalse((self.local.path(self.topic) / "codex_result.json").exists())

        # Host tick spawns independent read-only accept -> model accepts -> completes cleanly!
        before_n = len(self.spawned)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), before_n + 1)
        self.model(decision="stop")
        final_term = self.terminal()
        self.assertEqual(final_term["outcome"], "completed")
        self.assertAlmostEqual(final_term["spent"]["gpu_hours"], 0.25, places=6)

    def test_m1_history_with_3_verified_science_batches_does_not_false_trip_ops_recover(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer
        batch_counter = {"n": 0}

        def multi_batch_plan(packet):
            batch_counter["n"] += 1
            ans = orig_plan_answer(packet)
            if batch_counter["n"] <= 3:
                return ans
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            ans["plan"]["tasks"] = [dict(base_task, id="a01"), dict(base_task, id="a02")]
            ans["execution"] = {
                "a01": dict(base_exec),
                "a02": dict(base_exec, budget={"gpu_hours": 0.5, "cpu_seconds": 60}),
            }
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=multi_batch_plan):
            self.handoff()
            # Run 3 verified science batches to populate state["history"] with 3 accepted batches
            for _ in range(3):
                self.host.tick(spawn=self.spawn)
                self.model()  # plan
                self.model(outcome="completed")  # exec
                self.host.tick(spawn=self.spawn)
                self.model(decision="continue")  # accept
            # 4th batch: a01 completes, a02 crashes after GPU infra harvest
            self.host.tick(spawn=self.spawn)
            self.model()  # 4th plan
            self.model(outcome="completed")  # a01 completes
            self.host.tick(spawn=self.spawn)  # spawns a02

        self.assertEqual(len(self.ctrl.status(self.topic)["history"]), 3)
        exec2_mid = self.spawned[-1]
        bstate = self.host._state()
        job2 = bstate["jobs"][exec2_mid]
        exec2_id = job2["contract"]["id"]
        self.ctrl.start(self.topic, exec2_id, job2["attempt_id"])
        job2.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=701)
        self.save(self.state_path, bstate)
        with mock.patch.object(self.host, "_process_stamp", return_value=702):
            self.host.tick(spawn=self.spawn)

        harvest_p = self.repo / "experiments" / "nv77" / "m1_a02" / "m.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"status": "infrastructure", "request": exec2_id, "wall_seconds": 180.0, "cpu_seconds": 8.0}).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0501", "topic": self.topic, "argv_task": exec2_id, "status": "done",
                "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "result_sha256": sha,
                "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 180.0, "rc": 0}], "note": exec2_id,
            }],
        }), encoding="utf-8")

        mon_cid = "mon-cid-m1"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        self.host.reconcile_harvest_actual_cost(exec2_id, self.repo, apply=True)
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "M1 verified science history must not false-trip")
        self.assertEqual(ops_res["mode"], "in_place_batch")
        self.assertIsNotNone(ops_res["request"])

    def test_m4_tick_after_reconcile_harvest_before_settle_concludes_engineering_review_without_crash(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        claimed = self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        # Mark bridge reconcile_needed BEFORE host.tick() produces codex_result.json
        job.update(status="reconcile_needed", pid=None, worker_pid=None, note="crashed worker")
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", note="crashed worker")
        self.save(self.state_path, bstate)

        harvest_p = self.repo / claimed["workdir"] / "m4_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "completed", "request": exec_id, "attempt": job["attempt_id"],
            "wall_seconds": 360.0, "cpu_seconds": 20.0, "results": {"acc": 0.9},
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0601", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": job["attempt_id"]},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha, "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")

        # Run reconcile-harvest --science --apply BEFORE codex_result.json exists
        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertTrue(settled["applied"])

        mon_cid = "mon-cid-m4"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # Guard M4-1: jumping ahead to collect-harvest before codex_result.json exists MUST fail
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "codex_result.json"):
                self.ctrl.collect_harvest(self.topic, exec_id)

        # Guard M4-2: host.tick() after reconcile-harvest --apply MUST NOT crash with FileNotFoundError in collect();
        # instead it cleanly writes codex_result.json with review_kind='engineering'
        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertTrue(term["reason"].startswith(f"{exec_id}:"))

        # Now monitor can cleanly collect-harvest and ops-recover into read-only accept
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.collect_harvest(self.topic, exec_id)
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "M4 clean recovery after tick")
        self.assertEqual(ops_res["mode"], "science_harvest_accept")
        self.assertIsNotNone(ops_res["request"])

    def test_r3_m1_resumed_same_job_polling_window_consistent_across_collect_ensure_and_reconcile(self):
        from general_bridge import ResourceCostMismatch

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.25, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        harvest_p = self.repo / claimed["workdir"] / "t3b_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 120.0, "cpu_seconds": 25.0, "results": {"sr": 0.8},
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()

        # 1) T3b shape: attempt 1 resumed=True polling window (4500s queue wait) + attempt 2 (3600s) + harvest 120s.
        #    verify_collected_gpu_cost, ensure_gpu_available, and reconcile_harvest MUST all bill ~120s (0.033333 GPUh).
        t3b_row = {
            "id": "T3b", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            "status": "done", "node": "l40s-1", "reconcile_needed": False,
            "actual_gpuh": None, "vram_mib": 4000, "attempts": 2, "result_sha256": sha,
            "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
            "attempt_records": [
                {"attempt": 1, "wall_s": 4500.0, "rc": 3, "resumed": True},
                {"attempt": 2, "wall_s": 3600.0, "rc": 0, "resumed": False},
            ],
            "history": [{"ev": "dispatch"}, {"ev": "retry", "bound_resume": True}, {"ev": "exit", "rc": 0}],
            "note": exec_id,
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [t3b_row]}), encoding="utf-8"
        )
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.035)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.035, pid=None, worker_pid=None)
        self.save(self.state_path, bstate)
        self.assertAlmostEqual(
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25),
            0.035, places=6,
        )
        self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)

        # Also test reconcile_harvest --science on the same T3b shape (must bill 120s = 0.033333 GPUh, NOT 4620s!)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", actual_gpuh=None)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", actual_gpuh=None)
        self.save(self.state_path, bstate)
        dry = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertAlmostEqual(dry["proof"]["actual_gpuh"], round(120.0 / 3600.0, 6), places=6)

        # 2) Non-resumed failed prior attempt (rc=1, 720s) + short rerun (30s) -> BOTH verify_collected & ensure_gpu reject 0.01!
        raw_short = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 30.0, "cpu_seconds": 10.0, "results": {"sr": 0.8},
        }).encode("utf-8")
        harvest_p.write_bytes(raw_short)
        sha_short = hashlib.sha256(raw_short).hexdigest()
        t_non_resumed = dict(
            t3b_row,
            id="T3nr",
            result_sha256=sha_short,
            attempt_records=[
                {"attempt": 1, "wall_s": 720.0, "rc": 1, "resumed": False},
                {"attempt": 2, "wall_s": 30.0, "rc": 0, "resumed": False},
            ],
            history=[{"ev": "dispatch"}, {"ev": "exit", "rc": 1}, {"ev": "dispatch"}, {"ev": "exit", "rc": 0}],
        )
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [t_non_resumed]}), encoding="utf-8"
        )
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.01)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.01)
        self.save(self.state_path, bstate)
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.01, budget_gpu_hours=0.25)
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.01)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", actual_gpuh=None)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", actual_gpuh=None)
        self.save(self.state_path, bstate)
        dry_nr = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertAlmostEqual(dry_nr["proof"]["actual_gpuh"], round(750.0 / 3600.0, 6), places=6)

        # 3) Explicit unbound retry (history ev='retry', bound_resume=False) -> ALL THREE conservatively include 4500s!
        harvest_p.write_bytes(raw)
        t_unbound = dict(
            t3b_row,
            id="T3ub",
            history=[{"ev": "dispatch"}, {"ev": "retry", "bound_resume": False}, {"ev": "exit", "rc": 0}],
        )
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 4, "tasks": [t_unbound]}), encoding="utf-8"
        )
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.035)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.035)
        self.save(self.state_path, bstate)
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", actual_gpuh=None)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", actual_gpuh=None)
        self.save(self.state_path, bstate)
        dry_ub = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertAlmostEqual(dry_ub["proof"]["actual_gpuh"], round(4620.0 / 3600.0, 6), places=6)

        # 4) Nit 2: nested config flag {"eval": False} is NOT scientific evidence, while {"gate0_passed": False} IS!
        self.assertFalse(self.host._has_nonempty_science_payload({"status": "failed", "stage": "imports", "cfg": {"eval": False}}))
        self.assertTrue(self.host._has_nonempty_science_payload({"status": "failed", "gate0_passed": False}))

        # 5) P1 hardening: malformed history (dict or int) MUST raise explicitly across all three paths (never silently skip 4500s!)
        for bad_hist in ({"ev": "retry", "bound_resume": False}, 123):
            t_bad_hist = dict(t3b_row, id="T3bh", history=bad_hist)
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 5, "tasks": [t_bad_hist]}), encoding="utf-8"
            )
            bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.035)
            bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.035)
            self.save(self.state_path, bstate)
            with self.assertRaises(ResourceCostMismatch):
                self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
            with self.assertRaisesRegex(ValueError, "malformed history"):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)
            bstate["by_request_key"][exec_id].update(status="reconcile_needed", actual_gpuh=None)
            bstate["jobs"][exec_mid].update(status="reconcile_needed", actual_gpuh=None)
            self.save(self.state_path, bstate)
            with self.assertRaisesRegex(ValueError, "malformed history"):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)

        # 6) P1 hardening: missing SHA-bound harvest file MUST fail closed on BOTH verify_collected & ensure_gpu!
        t_miss_sha = dict(t3b_row, id="T3ms", argv=["--local-json", "experiments/nv77/missing_signed.json"])
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 6, "tasks": [t_miss_sha]}), encoding="utf-8"
        )
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.035)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.035)
        self.save(self.state_path, bstate)
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
        with self.assertRaisesRegex(ValueError, "missing SHA-bound harvest file"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)

        # 7) P1 hardening: remote duration parity (colab-g1/boden-4090d remote_dur=1800s > harvest 120s -> rejected on collect & ensure!)
        t_g1 = dict(t3b_row, id="T3g1", node="colab-g1")
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 7, "tasks": [t_g1]}), encoding="utf-8"
        )
        with mock.patch.object(self.host, "_read_g1_remote_duration", return_value=("job_g1", 1800.0)):
            with self.assertRaises(ResourceCostMismatch):
                self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
            with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)
            # Even if actual_gpuh=0.035 was pre-filled on the row, SHA-bound remote duration 1800s MUST still reject!
            t_g1_settled = dict(t_g1, actual_gpuh=0.035)
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 8, "tasks": [t_g1_settled]}), encoding="utf-8"
            )
            with self.assertRaises(ResourceCostMismatch):
                self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
            with self.assertRaisesRegex(ValueError, "exceeds accounted slot cost"):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)

        # 8) P1-2: unreadable SHA-bound harvest JSON MUST fail closed on BOTH collect & ensure!
        bad_raw = b"{not-json"
        bad_sha = hashlib.sha256(bad_raw).hexdigest()
        harvest_p.write_bytes(bad_raw)
        t_bad_json = dict(t3b_row, id="T3bj", result_sha256=bad_sha)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 9, "tasks": [t_bad_json]}), encoding="utf-8"
        )
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.035, budget_gpu_hours=0.25)
        with self.assertRaisesRegex(ValueError, "unreadable SHA-bound harvest JSON"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.035)

    def test_r3_m1_reopen_handoff_archives_reconciled_science_harvest_books_cost_without_zeroing(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        job.update(status="reconcile_needed", pid=None, worker_pid=None, note="crashed worker")
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", note="crashed worker")
        self.save(self.state_path, bstate)

        harvest_p = self.repo / claimed["workdir"] / "sci_reopen.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 180.0, "cpu_seconds": 42.5, "results": {"sr": 0.72},
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0701", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha, "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 180.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")

        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertTrue(settled["applied"])
        expected_gpu = settled["proof"]["actual_gpuh"]
        self.assertAlmostEqual(expected_gpu, 0.05, places=6)

        # tick produces codex_result.json (engineering review), then manager explicitly decides to reopen_handoff
        # (even with zero_side_effect_verified=True on approval, settled science harvest MUST be booked and NEVER zeroed!)
        self.host.tick(spawn=self.spawn)
        st_before = self.ctrl.status(self.topic)
        prev_gpu = float(st_before["spent"]["gpu_hours"])
        prev_cpu = float(st_before["spent"]["cpu_seconds"])
        rec = self._manager_recovery_record("sci-reopen-archive", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st_before["generation"], "request_sha256": st_before["requests"][exec_id]["request_sha256"],
            "direction_session": self.pack["direction_session"], "zero_side_effect_verified": True,
            "source": "manager override", "unavailable": "protocol pivot",
        })
        env_ctx = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }
        with mock.patch.dict(os.environ, env_ctx):
            reopened = self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertEqual(reopened["reopen_index"], 1)
        st_after = self.ctrl.status(self.topic)
        self.assertAlmostEqual(st_after["spent"]["gpu_hours"], prev_gpu + expected_gpu, places=6)
        self.assertAlmostEqual(st_after["spent"]["cpu_seconds"], prev_cpu + 42.5, places=6)
        self.assertIn(exec_id, st_after["reconciled_harvest_rks"])
        self.assertIn("T0701", st_after["reconciled_harvest_tids"])
        # Bridge actual_gpuh MUST remain positive 0.05, NEVER zeroed by zse_verified=True!
        final_bs = self.host._state()
        self.assertAlmostEqual(final_bs["by_request_key"][exec_id]["actual_gpuh"], expected_gpu, places=6)
        self.assertNotIn("zero_side_effect_archived", final_bs["by_request_key"][exec_id])

    def test_pr128_null_gpuh_or_cpu_collect_routes_engineering_and_ops_recover_unblocks(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()  # plan -> execution started

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]
        art = self.repo / claimed["workdir"] / "T0231.log"
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_text("source file exceeds 20 MiB\n", encoding="utf-8")
        art_sha = hashlib.sha256(art.read_bytes()).hexdigest()

        # Execution returns honest BLOCKED receipt with gpuh=None and cpu_seconds=None (NV505-09 shape)
        reply_obj = {
            "id": exec_id,
            "kind": job["contract"]["kind"],
            "attempt_id": att_id,
            "evidence_digest": job["contract"]["evidence_digest"],
            "verdict": "BLOCKED",
            "summary": "T0231 rejected in pre-staging (>20 MiB); gpuh and cpu_seconds unknown",
            "findings": [],
            "artifacts": [],
            "next": [],
            "gpuh": None,
            "general": {
                "role": "execution",
                "packet_sha256": rec["packet"]["sha256"],
                "token": claimed["token"],
                "outcome": "infrastructure",
                "artifacts": [{"path": art.relative_to(self.repo).as_posix(), "sha256": art_sha}],
                "cpu_seconds": None,
                "findings": [f"{art.relative_to(self.repo).as_posix()}#L1 staging rejected 23MB file"],
            },
        }
        attempt_dir = req_path.parent / "attempts" / att_id
        self.save(attempt_dir / "reply.json", reply_obj)
        self.save(req_path.with_name("reply.json"), reply_obj)
        rep_sha = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        bstate["jobs"][exec_mid].update(
            status="done", verdict="BLOCKED", rc=0, actual_gpuh=None, pid=None, worker_pid=None,
            local_receipt=True, reply_sha256=rep_sha,
        )
        bstate["by_request_key"][exec_id].update(status="done", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)

        # Tick must catch missing gpuh/cpu_seconds -> mark reconcile_needed + route review_kind='engineering'
        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertTrue(term["reason"].startswith(f"{exec_id}:"))
        self.assertIn("omitted gpuh, cpu_seconds (null)", term["reason"])
        after_bs = self.host._state()
        self.assertEqual(after_bs["by_request_key"][exec_id]["status"], "reconcile_needed")
        self.assertEqual(after_bs["jobs"][exec_mid]["status"], "reconcile_needed")
        self.assertIsNone(after_bs["by_request_key"][exec_id]["actual_gpuh"])

        # Now monitor audits T0231 in gpu_tasks.json as verified 0-GPU pre-staging failed
        out_rel = (Path(claimed["workdir"]) / "microscope.json").as_posix()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0231", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "failed", "node": "boden-4090d", "runner_pid": None,
                "attempts": 1, "rc": 1, "reconcile_needed": False, "actual_gpuh": 0.0,
                "argv": ["--task", exec_id, "--local-json", out_rel],
                "attempt_records": [{"attempt": 1, "remote_attempt": "T0231-a1", "node": "boden-4090d",
                                     "wall_s": 21.011, "rc": 1, "resumed": False, "cost_source": "queue_wall_clock"}],
                "history": [
                    {"at": 1, "ev": "dispatch", "node": "boden-4090d"},
                    {"at": 2, "ev": "exit", "rc": 1, "node": "boden-4090d", "remote_pending": False},
                    {"at": 3, "ev": "backfill_actual_gpuh", "by": "monitor", "actual_gpuh": 0.0,
                     "source": "boden_pre_staging_oversized_file_reject_0_gpu"},
                ],
            }],
        }), encoding="utf-8")

        mon_cid = "mon-cid-pr128"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            ops_res = self.ctrl.ops_recover(
                self.topic, self.due, "T0231 pre-staging reject verified 0 GPU",
                zero_side_effect_verified=True,
            )
        self.assertEqual(ops_res["mode"], "replan")
        self.assertIsNotNone(ops_res["request"])
        final_bs = self.host._state()
        self.assertEqual(final_bs["by_request_key"][exec_id]["status"], "done")
        self.assertEqual(final_bs["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertTrue(final_bs["by_request_key"][exec_id]["zero_side_effect_archived"])

    def test_pr128_completed_science_with_null_cpu_preserves_gpuh_and_settles_without_deadlock(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.5, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]

        # Real completed science harvest on disk (180s = 0.05 GPUh, cpu_seconds=22.0)
        harvest_p = self.repo / claimed["workdir"] / "sci_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 180.0, "cpu_seconds": 22.0, "results": {"acc": 0.88},
        }).encode("utf-8")
        harvest_p.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0801", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha, "argv": ["--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 180.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")

        # Execution wrote reply.json with known gpuh=0.06 > 0 but cpu_seconds=None (P1-1 & P1-2)
        reply_obj = {
            "id": exec_id, "kind": job["contract"]["kind"], "attempt_id": att_id,
            "evidence_digest": job["contract"]["evidence_digest"], "verdict": "DONE",
            "summary": "science completed; cpu_seconds missing", "findings": [], "artifacts": [], "next": [],
            "gpuh": 0.06,
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "completed",
                "artifacts": [{"path": harvest_p.relative_to(self.repo).as_posix(), "sha256": sha}],
                "cpu_seconds": None,
                "findings": [f"{harvest_p.relative_to(self.repo).as_posix()}#results acc=0.88"],
            },
        }
        attempt_dir = req_path.parent / "attempts" / att_id
        self.save(attempt_dir / "reply.json", reply_obj)
        self.save(req_path.with_name("reply.json"), reply_obj)
        rep_sha = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        bstate["jobs"][exec_mid].update(
            status="done", verdict="DONE", rc=0, actual_gpuh=0.06, pid=None, worker_pid=None,
            local_receipt=True, reply_sha256=rep_sha,
        )
        bstate["by_request_key"][exec_id].update(status="done", verdict="DONE", actual_gpuh=0.06)
        self.save(self.state_path, bstate)

        # Tick marks reconcile_needed + routes engineering while PRESERVING known actual_gpuh=0.06!
        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertTrue(term["reason"].startswith(f"{exec_id}:"))
        mid_bs = self.host._state()
        self.assertEqual(mid_bs["by_request_key"][exec_id]["status"], "reconcile_needed")
        self.assertAlmostEqual(mid_bs["by_request_key"][exec_id]["actual_gpuh"], 0.06, places=6)

        # Monitor settles via reconcile-harvest --science -> collect-harvest -> ops-recover (NO deadlock, preserves >= 0.06 GPUh!)
        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertTrue(settled["applied"])
        self.assertTrue(settled["proof"].get("null_cost_reply_override"))
        self.assertAlmostEqual(settled["proof"]["actual_gpuh"], 0.06, places=6)
        mon_cid = "mon-cid-sci-nullcpu"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.collect_harvest(self.topic, exec_id)
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "settled completed science after null cpu_seconds")
        self.assertEqual(ops_res["mode"], "science_harvest_accept")
        self.assertIsNotNone(ops_res["request"])
        st_after = self.ctrl.status(self.topic)
        self.assertAlmostEqual(st_after["spent"]["gpu_hours"], 0.06, places=6)
        self.assertAlmostEqual(st_after["spent"]["cpu_seconds"], 22.0, places=6)

    def test_pr128_legacy_done_blocked_null_gpuh_reopen_and_strict_negatives(self):
        import copy
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]
        art = self.repo / claimed["workdir"] / "T0231.log"
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_text("reject\n", encoding="utf-8")
        art_sha = hashlib.sha256(art.read_bytes()).hexdigest()

        good_reply = {
            "id": exec_id,
            "kind": job["contract"]["kind"],
            "attempt_id": att_id,
            "evidence_digest": job["contract"]["evidence_digest"],
            "verdict": "BLOCKED",
            "gpuh": None,
            "general": {
                "role": "execution",
                "packet_sha256": rec["packet"]["sha256"],
                "token": claimed["token"],
                "outcome": "infrastructure",
                "artifacts": [{"path": art.relative_to(self.repo).as_posix(), "sha256": art_sha}],
                "cpu_seconds": None,
                "findings": [f"{art.relative_to(self.repo).as_posix()}#L1 rejected"],
            },
        }
        self.save(req_path.with_name("reply.json"), good_reply)
        bstate["jobs"][exec_mid].update(status="done", verdict="BLOCKED", actual_gpuh=None, pid=None, worker_pid=None)
        bstate["by_request_key"][exec_id].update(status="done", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)

        # Simulate legacy scientific codex_result.json (already produced before PR #128 deployed)
        import general_local
        area = self.ctrl.path(self.topic)
        st_raw = self.ctrl.status(self.topic)
        general_local.publish_result(
            self.ctrl, area, st_raw, "review",
            "resource budgets require finite nonnegative gpu_hours and cpu_seconds",
            review_kind="scientific",
        )

        out_rel = (Path(claimed["workdir"]) / "microscope.json").as_posix()
        good_task = {
            "id": "T0231", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            "status": "failed", "node": "boden-4090d", "runner_pid": None,
            "attempts": 1, "rc": 1, "reconcile_needed": False, "actual_gpuh": 0.0,
            "argv": ["--task", exec_id, "--local-json", out_rel],
            "attempt_records": [{"attempt": 1, "node": "boden-4090d", "wall_s": 21.011, "rc": 1, "resumed": False}],
            "history": [
                {"at": 1, "ev": "dispatch", "node": "boden-4090d"},
                {"at": 2, "ev": "exit", "rc": 1, "node": "boden-4090d", "remote_pending": False},
                {"at": 3, "ev": "backfill_actual_gpuh", "by": "monitor", "actual_gpuh": 0.0,
                 "source": "boden_pre_staging_oversized_file_reject_0_gpu"},
            ],
        }

        # Negative matrix: every single security invariant MUST hold on BOTH host & bridge (incl. P0-1, P0-3, P0-4, P1-5)
        bad_cases = [
            ("missing_backfill", lambda t: t["history"].pop()),
            ("non_monitor_backfill", lambda t: t["history"][-1].update(by="direction")),
            ("empty_source", lambda t: t["history"][-1].update(source="   ")),
            ("arbitrary_non_prestaging_source", lambda t: t["history"][-1].update(source="manual_override")),
            ("backfill_only_no_dispatch_exit", lambda t: t.update(history=[t["history"][-1]])),
            ("positive_backfill", lambda t: t.update(actual_gpuh=0.05) or t["history"][-1].update(actual_gpuh=0.05)),
            ("rerun_after_backfill", lambda t: t["history"].append({"at": 4, "ev": "exit", "rc": 1})),
            ("zero_rc", lambda t: t.update(rc=0)),
            ("remote_job_id", lambda t: t.update(remote_job_id="p123_abc")),
            ("record_remote_job_id", lambda t: t["attempt_records"][0].update(remote_job_id="p123_abc")),
            ("record_32hex_remote_attempt", lambda t: t["attempt_records"][0].update(remote_attempt="a" * 32)),
            ("record_remote_cost_source", lambda t: t["attempt_records"][0].update(cost_source="remote_wall_clock")),
            ("history_remote_job_id", lambda t: t["history"][1].update(remote_job_id="p123_abc")),
            ("foreign_cg_attempt", lambda t: t["codex_general"].update(attempt="a9_deadbeef")),
            ("missing_explicit_binding_note_only", lambda t: t.update(argv_task="", codex_general={}, note=f"audit {exec_id}")),
            ("foreign_argv_task_flag", lambda t: t.update(argv=["--task", "foreign-req", "--local-json", out_rel])),
            ("missing_argv_task_flag", lambda t: t.update(argv=["--local-json", out_rel])),
            ("top_level_32hex_remote_attempt", lambda t: t.update(remote_attempt="b" * 32)),
            ("negated_source_not_pre_staging", lambda t: t["history"][-1].update(source="not_pre_staging_remote_executed")),
            ("negated_source_no_pre_staging", lambda t: t["history"][-1].update(source="no_pre_staging_0_gpu")),
            ("reversed_exit_before_dispatch", lambda t: t.update(history=[t["history"][1], t["history"][0], t["history"][2]])),
            ("malformed_codex_general_string", lambda t: t.update(codex_general="bad")),
            ("result_sha256", lambda t: t.update(result_sha256="a" * 64)),
            ("reconcile_needed", lambda t: t.update(reconcile_needed=True)),
            ("resumed_record", lambda t: t["attempt_records"][0].update(resumed=True)),
            ("runner_lost_history", lambda t: t["history"].insert(1, {"at": 1.5, "ev": "runner_lost"})),
        ]
        for label, mutate in bad_cases:
            bad = copy.deepcopy(good_task)
            mutate(bad)
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 2, "tasks": [bad]}), encoding="utf-8"
            )
            with self.assertRaises(ValueError, msg=f"host must reject {label}"):
                self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
            with self.assertRaises(ValueError, msg=f"bridge must reject {label}"):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, allow_verified_zero_cost_cancelled=True)

        # P0-1/P0-4: cancelled task with foreign codex_general.attempt OR contradictory --task MUST be rejected on BOTH sides!
        bad_cancel_base = {
            "id": "T0239", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
            "argv": ["--task", exec_id, "--local-json", out_rel],
            "attempt_records": [],
            "history": [{"at": 1, "ev": "cancel", "confirmed_stopped": True}],
        }
        for c_label, c_mut in (
            ("cancel_foreign_attempt", lambda t: t["codex_general"].update(attempt="a9_deadbeef")),
            ("cancel_contradictory_task_flag", lambda t: t.update(argv=["--task", "other-req", "--local-json", out_rel])),
        ):
            bc = copy.deepcopy(bad_cancel_base)
            c_mut(bc)
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 2, "tasks": [bc]}), encoding="utf-8"
            )
            with self.assertRaises(ValueError, msg=f"host must reject {c_label}"):
                self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
            with self.assertRaises(ValueError, msg=f"bridge must reject {c_label}"):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, allow_verified_zero_cost_cancelled=True)

        # P0-4 substring note without explicit binding: host MUST reject and bridge predicate MUST return False
        bad_sub = copy.deepcopy(good_task)
        bad_sub.update(argv_task="", codex_general={}, note=f"{exec_id}-other")
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [bad_sub]}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
        self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_pre_staging_failed(bad_sub, exec_id))

        # P1-5: unverified failed row with actual_gpuh=0.0 and [0.001, 180] wall MUST be rejected even for tiny 0.000001 GPUh!
        from general_bridge import ResourceCostMismatch
        bad_unverified_zero = copy.deepcopy(good_task)
        bad_unverified_zero["attempts"] = 2
        bad_unverified_zero["attempt_records"] = [
            {"attempt": 1, "wall_s": 0.001, "rc": 1, "resumed": False},
            {"attempt": 2, "wall_s": 180.0, "rc": 1, "resumed": False},
        ]
        bad_unverified_zero["history"].pop()
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [bad_unverified_zero]}), encoding="utf-8"
        )
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.0, budget_gpu_hours=0.9)
        with self.assertRaises(ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.000001, budget_gpu_hours=0.9)

        # P1-3: omitted 'gpuh' key in raw attempts/<att>/reply.json vs normalized 'gpuh': None in parent reply.json MUST NOT conflict!
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [good_task]}), encoding="utf-8"
        )
        raw_omitted = copy.deepcopy(good_reply)
        raw_omitted.pop("gpuh", None)
        att_rep_p = req_path.parent / "attempts" / att_id / "reply.json"
        self.save(att_rep_p, raw_omitted)
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
        att_rep_p.unlink()

        # P1-2(b): known positive cpu_seconds on BLOCKED+gpuh=None receipt MUST be booked into state['spent']['cpu_seconds'] on reopen!
        good_reply_with_cpu = copy.deepcopy(good_reply)
        good_reply_with_cpu["general"]["cpu_seconds"] = 123.5
        self.save(req_path.with_name("reply.json"), good_reply_with_cpu)

        # Negative: existing output file or .pending reservation MUST be rejected
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [good_task]}), encoding="utf-8"
        )
        out_p = self.repo / out_rel
        for fname in (out_p, out_p.with_name(out_p.name + ".pending")):
            fname.write_text("{}", encoding="utf-8")
            try:
                with self.assertRaises(ValueError):
                    self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
                with self.assertRaises(ValueError):
                    self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, allow_verified_zero_cost_cancelled=True)
            finally:
                fname.unlink()

        # Negative: empty gpu_tasks.json with allow_gpu=True + gpuh=None reply MUST still be rejected
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "original reply has gpuh=None"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])

        # Negative: mixed good T0231 + active/running task with whitespace-padded codex_general.request MUST be rejected!
        active_padded = {
            "id": "T0233", "status": "running", "actual_gpuh": 1.0,
            "codex_general": {"request": f" {exec_id} ", "attempt": att_id},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 4, "tasks": [good_task, active_padded]}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])

        # Negative: mixed good T0231 + unverified failed T0232 MUST be rejected
        bad2 = copy.deepcopy(good_task)
        bad2["id"] = "T0232"
        bad2["history"].pop()
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [good_task, bad2]}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])

        # Negative: non-BLOCKED verdict or completed outcome with gpuh=None MUST be rejected
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [good_task]}), encoding="utf-8"
        )
        bad_rep = copy.deepcopy(good_reply)
        bad_rep["general"]["outcome"] = "completed"
        self.save(req_path.with_name("reply.json"), bad_rep)
        with self.assertRaisesRegex(ValueError, "original reply has gpuh=None"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
        self.save(req_path.with_name("reply.json"), good_reply_with_cpu)

        # Negative: zse=False manager record MUST be rejected; Positive: zse=True succeeds cleanly and books known 123.5 cpu_seconds!
        prev_cpu_before = float(st_raw["spent"]["cpu_seconds"])
        rec_no_zse = self._manager_recovery_record("nv505-09-no-zse", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st_raw["generation"], "request_sha256": st_raw["requests"][exec_id]["request_sha256"],
            "direction_session": self.pack["direction_session"], "zero_side_effect_verified": False,
            "source": "manager", "unavailable": "pre-staging reject",
        })
        rec_zse = self._manager_recovery_record("nv505-09-zse", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st_raw["generation"], "request_sha256": st_raw["requests"][exec_id]["request_sha256"],
            "direction_session": self.pack["direction_session"], "zero_side_effect_verified": True,
            "source": "manager", "unavailable": "pre-staging reject",
        })
        env_ctx = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }
        with mock.patch.dict(os.environ, env_ctx):
            with self.assertRaises(ValueError):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec_no_zse)
            reopened = self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec_zse)
        self.assertEqual(reopened["reopen_index"], 1)
        st_after_zse = self.ctrl.status(self.topic)
        self.assertAlmostEqual(st_after_zse["spent"]["cpu_seconds"], prev_cpu_before + 123.5, places=6)
        self.assertIn(exec_id, st_after_zse.get("booked_zero_gpu_cpu_rks") or [])
        final_bs = self.host._state()
        self.assertEqual(final_bs["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertTrue(final_bs["by_request_key"][exec_id]["zero_side_effect_archived"])

    def test_pr128_can_retry_engineering_queue_mismatch_routes_engineering_and_ops_recover(self):
        import os

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.5, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()  # plan -> exec
        # Complete an infrastructure execution (0 GPUh) and accept with continuation='continue'
        self.model(outcome="infrastructure")
        # Pause right before accept finishes next plan by injecting an unverified failed queue row for prev_rk
        st_pre = self.ctrl.status(self.topic)
        prev_slot = next(iter(st_pre["batch"]["items"].values()))
        prev_rk = prev_slot["request"]
        prev_att = prev_slot["attempt"]
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 3, "tasks": [
                {"id": "T1", "status": "failed", "topic": self.topic, "argv_task": prev_rk,
                 "actual_gpuh": 0.10, "reconcile_needed": False},
            ],
        }), encoding="utf-8")
        # accept finishes batch -> moves to history[-1] -> advance calls can_retry_engineering ->
        # ensure_gpu_available rejects unverified 0.10 GPUh row on 0-GPU slot -> review_kind='engineering'!
        self.model(decision="continue")
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")
        self.assertEqual(term["review_kind"], "engineering")
        self.assertIn(f"{prev_rk}: queue_reconcile_required disputed_tasks=T1@{prev_rk} |", term["reason"])

        mon_cid = "mon-cid-qmm"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # While gpu_tasks.json still mismatches, ops-recover MUST refuse
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "history queue reconciliation still failing"):
                self.ctrl.ops_recover(self.topic, self.due, "premature retry before fixing queue")

        # P0-2: deleting T1 (tasks=[]), hollow {"id":"T1"}, whitespace-padded argv_task, or rebinding T1 MUST ALL be refused!
        for launder_tasks in (
            [],
            [{"id": "T1"}],
            [{"id": "T1", "status": "failed", "argv_task": f" {prev_rk} ", "actual_gpuh": 0.10, "reconcile_needed": False}],
            [{"id": "T1", "status": "cancelled", "argv_task": "other-req", "reconcile_needed": False}],
        ):
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 2, "tasks": launder_tasks}), encoding="utf-8"
            )
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "vanished|unbound"):
                    self.ctrl.ops_recover(self.topic, self.due, "attempting to launder disputed task")

        # P0-2 + P1-4: mixed [disputed_task, None] still captures T1 in disputed_tasks, and tasks=[None] raises ResourceCostMismatch!
        import general_local
        from general_bridge import ResourceCostMismatch
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [
                {"id": "T1", "status": "failed", "topic": self.topic, "argv_task": prev_rk, "actual_gpuh": 0.10},
                None,
            ]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ResourceCostMismatch, "disputed_tasks=T1"):
            general_local.can_retry_engineering(self.ctrl, self.ctrl.status(self.topic))
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [None]}), encoding="utf-8"
        )
        with self.assertRaises(ResourceCostMismatch):
            general_local.can_retry_engineering(self.ctrl, self.ctrl.status(self.topic))

        # P1-6: verify stage preservation (if continuation/accepted advanced stage, ops_recover preserves it!)
        area = self.ctrl.path(self.topic)
        st_mod = json.loads((area / "state.json").read_text(encoding="utf-8"))
        st_mod["history"][-1]["continuation"]["stage"] = "confirmation"
        (area / "state.json").write_text(json.dumps(st_mod), encoding="utf-8")

        # Once monitor affirmatively reconciles T1 (verified 0-cost pre-staging failed with exact attempt binding), ops-recover cleanly arms next plan!
        out_rel = "experiments/nv77/unproduced_pr128.json"
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T1", "topic": self.topic, "argv_task": prev_rk,
                "codex_general": {"topic": self.topic, "request": prev_rk, "attempt": prev_att},
                "status": "failed", "node": "boden-4090d", "runner_pid": None,
                "attempts": 1, "rc": 1, "reconcile_needed": False, "actual_gpuh": 0.0,
                "argv": ["--task", prev_rk, "--local-json", out_rel],
                "attempt_records": [{"attempt": 1, "remote_attempt": "T1-a1", "node": "boden-4090d",
                                     "wall_s": 12.0, "rc": 1, "resumed": False, "cost_source": "queue_wall_clock"}],
                "history": [
                    {"at": 1, "ev": "dispatch", "node": "boden-4090d"},
                    {"at": 2, "ev": "exit", "rc": 1, "node": "boden-4090d", "remote_pending": False},
                    {"at": 3, "ev": "backfill_actual_gpuh", "by": "monitor", "actual_gpuh": 0.0,
                     "source": "pre_staging_reject_0_gpu"},
                ],
            }],
        }), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            ops_res = self.ctrl.ops_recover(self.topic, self.due, "reconciled queue row as verified 0-GPU pre-staging failed")
        self.assertEqual(ops_res["mode"], "replan_after_queue_reconcile")
        self.assertIsNotNone(ops_res["request"])
        new_handoff = json.loads((area / "codex_handoff.json").read_text(encoding="utf-8"))
        self.assertEqual(new_handoff["research"]["stage"], "confirmation")

    def test_pr128_r2_hardening_null_override_cpu_infra_ceil_and_nv601_04_zse_ops_cap(self):
        import copy
        import os
        import general_local
        import plan_strategy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]

        # 1) P1-1(R2) + P1-2(R2): positive gpuh=0.0600004 + null cpu_seconds + malformed tasks=[None] preserves actual_gpuh!
        #    AND infrastructure harvest (science=False) settles without deadlock and rounds 0.0600004 UP to 0.060001!
        harvest_p = self.repo / claimed["workdir"] / "infra_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw_infra = json.dumps({
            "status": "infrastructure", "request": exec_id, "attempt": att_id,
            "wall_seconds": 180.0, "cpu_seconds": 22.0,
        }).encode("utf-8")
        harvest_p.write_bytes(raw_infra)
        sha_infra = hashlib.sha256(raw_infra).hexdigest()

        reply_infra = {
            "id": exec_id, "kind": job["contract"]["kind"], "attempt_id": att_id,
            "evidence_digest": job["contract"]["evidence_digest"], "verdict": "BLOCKED",
            "summary": "infra fail with known gpuh=0.0600004 and null cpu", "findings": [], "artifacts": [], "next": [],
            "gpuh": 0.0600004,
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "infrastructure",
                "artifacts": [{"path": harvest_p.relative_to(self.repo).as_posix(), "sha256": sha_infra}],
                "cpu_seconds": None,
                "findings": [f"{harvest_p.relative_to(self.repo).as_posix()}#status infra fail"],
            },
        }
        attempt_dir = req_path.parent / "attempts" / att_id
        self.save(attempt_dir / "reply.json", reply_infra)
        self.save(req_path.with_name("reply.json"), reply_infra)
        rep_sha = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        bstate["jobs"][exec_mid].update(
            status="done", verdict="BLOCKED", rc=0, actual_gpuh=0.0600004, pid=None, worker_pid=None,
            local_receipt=True, reply_sha256=rep_sha,
        )
        bstate["by_request_key"][exec_id].update(status="done", verdict="BLOCKED", actual_gpuh=0.0600004)
        self.save(self.state_path, bstate)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [None]}), encoding="utf-8"
        )
        self.host.tick(spawn=self.spawn)
        mid_bs = self.host._state()
        self.assertEqual(mid_bs["by_request_key"][exec_id]["status"], "reconcile_needed")
        self.assertAlmostEqual(mid_bs["by_request_key"][exec_id]["actual_gpuh"], 0.0600004, places=7)

        # Fix queue with matching infra harvest row; verify {} and foreign BLOCKED reply CANNOT trigger science override!
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T0901", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha_infra, "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 180.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")
        # Foreign/empty {} reply AND duplicate-JSON-key reply MUST NOT qualify for override (even if attempt_id mismatched!)
        self.save(req_path.with_name("reply.json"), {})
        self.save(attempt_dir / "reply.json", {})
        with self.assertRaisesRegex(ValueError, "does not qualify for null-cost override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        dup_raw = (
            '{"id":"other","id":"' + exec_id + '","attempt_id":"' + att_id + '","evidence_digest":"'
            + job["contract"]["evidence_digest"] + '","gpuh":0.06,"general":{"role":"execution","outcome":"infrastructure","cpu_seconds":null}}'
        )
        req_path.with_name("reply.json").write_text(dup_raw, encoding="utf-8")
        (attempt_dir / "reply.json").write_text(dup_raw, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not qualify for null-cost override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        # Restore authentic infra null-cpu reply -> infra reconcile succeeds AND rounds 0.0600004 UP to 0.060001!
        self.save(req_path.with_name("reply.json"), reply_infra)
        self.save(attempt_dir / "reply.json", reply_infra)
        # Science override MUST still reject infra BLOCKED reply!
        with self.assertRaisesRegex(ValueError, "does not qualify for null-cost override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        # Check CPU max preservation: if null-gpuh science reply reported 123.5s CPU vs harvest 22s, total_cpu_s == 123.5!
        raw_sci = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 180.0, "cpu_seconds": 22.0, "results": {"acc": 0.9},
        }).encode("utf-8")
        harvest_p.write_bytes(raw_sci)
        sha_sci = hashlib.sha256(raw_sci).hexdigest()
        qt_sci = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))
        qt_sci["tasks"][0]["result_sha256"] = sha_sci
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(qt_sci), encoding="utf-8")
        reply_sci_cpu = dict(reply_infra, verdict="DONE", gpuh=None, general=dict(reply_infra["general"], outcome="completed", cpu_seconds=123.5))
        self.save(req_path.with_name("reply.json"), reply_sci_cpu)
        self.save(attempt_dir / "reply.json", reply_sci_cpu)
        bs_null_gpu = self.host._state()
        bs_null_gpu["by_request_key"][exec_id]["actual_gpuh"] = None
        bs_null_gpu["jobs"][exec_mid]["actual_gpuh"] = None
        bs_null_gpu["jobs"][exec_mid]["reply_sha256"] = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        self.save(self.state_path, bs_null_gpu)
        dry_sci = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertAlmostEqual(dry_sci["proof"]["cpu_seconds"], 123.5, places=6)

        # R5 P1-2: if attempt reply reports gpuh=1.0 + cpu_seconds=None while row/job actual_gpuh is None,
        #          science harvest MUST preserve >= 1.0 GPUh floor (never underbill to 0.05)!
        reply_sci_gpu1 = dict(reply_infra, verdict="DONE", gpuh=1.0, general=dict(reply_infra["general"], outcome="completed", cpu_seconds=None))
        self.save(req_path.with_name("reply.json"), reply_sci_gpu1)
        self.save(attempt_dir / "reply.json", reply_sci_gpu1)
        bs_null_gpu["jobs"][exec_mid]["reply_sha256"] = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        self.save(self.state_path, bs_null_gpu)
        dry_sci_gpu1 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertAlmostEqual(dry_sci_gpu1["proof"]["actual_gpuh"], 1.0, places=6)

        # R5 P1-1: mismatched attempt_id with NO reply files MUST still reject science=False infra reconcile!
        req_path.with_name("reply.json").unlink()
        (attempt_dir / "reply.json").unlink()
        bs_bad_att = self.host._state()
        bs_bad_att["jobs"][exec_mid]["attempt_id"] = "a9_mismatch"
        bs_bad_att["jobs"][exec_mid].pop("reply_sha256", None)
        self.save(self.state_path, bs_bad_att)
        with self.assertRaisesRegex(ValueError, "matching non-empty attempt_id"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        bs_bad_att["jobs"][exec_mid]["attempt_id"] = att_id
        self.save(self.state_path, bs_bad_att)

        # Restore infra harvest + preserved 0.0600004 and complete full infra settlement (reconcile-harvest + G reconcile)
        harvest_p.write_bytes(raw_infra)
        qt_sci["tasks"][0]["result_sha256"] = sha_infra
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(qt_sci), encoding="utf-8")
        self.save(req_path.with_name("reply.json"), reply_infra)
        self.save(attempt_dir / "reply.json", reply_infra)
        bs_null_gpu["by_request_key"][exec_id]["actual_gpuh"] = 0.0600004
        bs_null_gpu["jobs"][exec_mid]["actual_gpuh"] = 0.0600004
        bs_null_gpu["jobs"][exec_mid]["reply_sha256"] = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        self.save(self.state_path, bs_null_gpu)
        settled_infra = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertAlmostEqual(settled_infra["proof"]["actual_gpuh"], 0.060001, places=6)
        mon_cid = "mon-cid-r2h"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            rec_out = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        self.assertAlmostEqual(self.ctrl.status(self.topic)["spent"]["gpu_hours"], 0.060001, places=6)
        self.assertAlmostEqual(rec_out["harvest_reconcile"]["actual_gpuh"], 0.060001, places=6)

        # 2) NV601-04 regression: fresh topic (history=[], spent=0) after 0-GPU zero_side_effect_verified=True ops-recover
        #    MUST allow its original 0.75 GPUh scientific Stage-0a plan (not capped at 0.15 GPUh)!
        area = self.ctrl.path(self.topic)
        st_nv601 = {
            "local_handoff": "h_ops_zse_1",
            "history": [],
            "requests": {},
            "reopened_batches": [{
                "reopen_index": 1, "after_history_len": 0,
                "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": True},
            }],
            "local_reopens": [{
                "index": 1, "new_handoff_sha256": "h_ops_zse_1", "approval": None,
                "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": True},
            }],
        }
        self.assertEqual(general_local._engineering_sign_streak(st_nv601, controller=self.ctrl, area=area), (False, 0.0))
        # Contrast: if zero_side_effect_verified is False (unverified or paid), cap MUST stay engaged!
        st_nv601_unv = {
            **st_nv601,
            "reopened_batches": [{
                "reopen_index": 1, "after_history_len": 0,
                "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": False},
            }],
        }
        self.assertEqual(general_local._engineering_sign_streak(st_nv601_unv, controller=self.ctrl, area=area), (True, 0.0))

    def test_pr142_r6_m1_m2_m3_and_s1_s2_s3_regressions(self):
        """PR #142 R6 regressions:
        M1: Real host-promoted raw attempts/<att>/reply.json (no kind/attempt_id/evidence_digest/gpuh) through _finish_local -> tick -> reconcile-harvest -> collect-harvest;
        M2: 0-GPU reply with verdict OK/DONE + gpuh=None + outcome=infrastructure accepted by _verify_zero_cost_candidate;
        M3: Multi-slot (T2@rk_2) + historical (T3@rk_0) + topic-level (T4@TOPIC) disputed queue recovery + anti-rebind laundering;
        S1/S2/S3: Missing Bridge state fail-closed, mixed manager+ZSE ops-recover 0.15 cap, pre_staging label no false-positive on no_/not_/errno_."""
        import copy
        import os
        import general_local
        import plan_strategy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]
        attempt_dir = req_path.parent / "attempts" / att_id
        attempt_dir.mkdir(parents=True, exist_ok=True)

        harvest_p = self.repo / claimed["workdir"] / "sci_out.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw_sci = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 180.0, "cpu_seconds": 25.0, "results": {"sr": 0.81},
        }).encode("utf-8")
        harvest_p.write_bytes(raw_sci)
        sha_sci = hashlib.sha256(raw_sci).hexdigest()

        # M1: Write RAW Codex attempts/<att>/reply.json WITHOUT host-bound kind/attempt_id/evidence_digest/gpuh!
        raw_codex_reply = {
            "id": exec_id,
            "verdict": "DONE",
            "summary": "real codex raw reply omitting host-bound fields and gpuh",
            "findings": [], "artifacts": [], "next": [],
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "completed",
                "artifacts": [{"path": harvest_p.relative_to(self.repo).as_posix(), "sha256": sha_sci}],
                "cpu_seconds": 40.0,
                "findings": [f"{harvest_p.relative_to(self.repo).as_posix()}#sr 0.81"],
            },
        }
        self.save(attempt_dir / "reply.json", raw_codex_reply)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T1421", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha_sci,
                "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 180.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")

        # Promote via REAL host _finish_local() so parent reply.json gets host-bound fields while attempts/<att>/reply.json stays raw!
        promoted = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
        self.assertIsNotNone(promoted)
        self.assertIsNone(promoted["gpuh"])
        self.host._publish_reply(req_path, attempt_dir, promoted)
        raw_on_disk = json.loads((attempt_dir / "reply.json").read_text(encoding="utf-8"))
        self.assertNotIn("attempt_id", raw_on_disk)
        self.assertNotIn("evidence_digest", raw_on_disk)
        self.assertNotIn("kind", raw_on_disk)
        self.assertNotIn("gpuh", raw_on_disk)

        rep_sha = hashlib.sha256(req_path.with_name("reply.json").read_bytes()).hexdigest()
        bstate["jobs"][exec_mid].update(
            status="done", verdict="DONE", rc=0, actual_gpuh=None, pid=None, worker_pid=None,
            local_receipt=True, reply_sha256=rep_sha,
        )
        bstate["by_request_key"][exec_id].update(status="done", verdict="DONE", actual_gpuh=None)
        self.save(self.state_path, bstate)

        # tick() -> collect() detects gpuh=None -> routes reconcile_needed + engineering!
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.host._state()["by_request_key"][exec_id]["status"], "reconcile_needed")

        # Divergent parent vs isolated reply MUST be rejected!
        tampered_parent = dict(promoted, summary="tampered parent summary")
        self.save(req_path.with_name("reply.json"), tampered_parent)
        with self.assertRaisesRegex(ValueError, "does not qualify for null-cost override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        # Restore real promoted parent reply -> reconcile-harvest --science --apply -> G collect-harvest MUST SUCCEED!
        self.host._publish_reply(req_path, attempt_dir, promoted)
        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertTrue(settled["proof"]["null_cost_reply_override"])
        self.assertAlmostEqual(settled["proof"]["actual_gpuh"], 0.05, places=6)
        self.assertAlmostEqual(settled["proof"]["cpu_seconds"], 40.0, places=6)

        mon_cid = "mon-cid-r6-m1"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            col_out = self.ctrl.collect_harvest(self.topic, exec_id)
        self.assertEqual(col_out["outcome"], "completed")
        self.assertAlmostEqual(col_out["spent"]["gpu_hours"], 0.05, places=6)

        # M2 + M1(L1176 explicit null attempt_id): 0-GPU verdict="OK"/"DONE"/"BLOCKED" + gpuh=None + outcome="infrastructure"
        # accepted by _verify_zero_cost_candidate (both cpu-only and verified pre-staging failed queue row),
        # while outcome="completed", duplicate JSON keys, tampered reply_sha256, and contradictory queue bindings MUST reject!
        good_pre_row = {
            "id": "T_S3", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            "status": "failed", "reconcile_needed": False, "rc": 1, "actual_gpuh": 0.0,
            "attempts": 1, "argv": ["--task", exec_id, "--local-json", "experiments/s3_none.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 5.0, "cost_source": "queue_wall_clock"}],
            "history": [
                {"ev": "dispatch"}, {"ev": "exit", "rc": 1},
                {"ev": "backfill_actual_gpuh", "by": "monitor", "actual_gpuh": 0.0,
                 "source": "boden_pre_staging_no_remote_upload_0_gpu"},
            ],
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [good_pre_row]}), encoding="utf-8"
        )
        for v_ok in ("OK", "DONE", "BLOCKED"):
            raw_z = {
                "id": exec_id, "verdict": v_ok, "attempt_id": None, "evidence_digest": None,
                "summary": f"zero-gpu infra with verdict={v_ok}", "findings": [], "artifacts": [], "next": [],
                "general": {
                    "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                    "outcome": "infrastructure", "artifacts": [], "cpu_seconds": 3.5, "findings": [],
                },
            }
            self.save(attempt_dir / "reply.json", raw_z)
            prom_z = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
            self.assertIsNotNone(prom_z)
            prom_z_sha = self.host._publish_reply(req_path, attempt_dir, prom_z)
            bs_z = self.host._state()
            bs_z["by_request_key"][exec_id].update(status="reconcile_needed", verdict=v_ok, actual_gpuh=None)
            bs_z["jobs"][exec_mid].update(
                status="reconcile_needed", verdict=v_ok, actual_gpuh=None, pid=None, worker_pid=None, reply_sha256=prom_z_sha
            )
            self.save(self.state_path, bs_z)
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # R6-P1-2: Coordinated tampering of BOTH parent and attempt reply.json against stored reply_sha256 MUST reject!
        tampered_z = dict(raw_z, general=dict(raw_z["general"], cpu_seconds=0.0))
        self.save(attempt_dir / "reply.json", tampered_z)
        self.host._publish_reply(req_path, attempt_dir, self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id))
        with self.assertRaisesRegex(ValueError, "sha256 tampered"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # R6-P1-1: Duplicate JSON keys ("gpuh":2.5,"gpuh":null) in zero-cost verification MUST reject!
        dup_z_raw = '{"id":"' + exec_id + '","verdict":"BLOCKED","gpuh":2.5,"gpuh":null,"general":{"role":"execution","outcome":"infrastructure"}}'
        req_path.with_name("reply.json").write_text(dup_z_raw, encoding="utf-8")
        (attempt_dir / "reply.json").write_text(dup_z_raw, encoding="utf-8")
        bs_z = self.host._state()
        bs_z["jobs"][exec_mid]["reply_sha256"] = hashlib.sha256(dup_z_raw.encode("utf-8")).hexdigest()
        self.save(self.state_path, bs_z)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # R6-P1-4: Contradictory binding (argv_task=exec_id, codex_general.request=other, actual_gpuh=1.5) MUST NOT be skipped!
        self.save(attempt_dir / "reply.json", raw_z)
        prom_z = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
        prom_z_sha = self.host._publish_reply(req_path, attempt_dir, prom_z)
        bs_z["jobs"][exec_mid]["reply_sha256"] = prom_z_sha
        self.save(self.state_path, bs_z)
        contradict_paid = {
            "id": "T_CONTRA", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": "other-req", "attempt": att_id},
            "status": "done", "reconcile_needed": False, "rc": 0, "actual_gpuh": 1.5,
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 4, "tasks": [good_pre_row, contradict_paid]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "lacks verified zero-cost proof"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [good_pre_row]}), encoding="utf-8"
        )

        # Outcome="completed" with gpuh=None MUST STILL be refused for zero-cost reconciliation!
        raw_z_comp = dict(raw_z, general=dict(raw_z["general"], outcome="completed"))
        self.save(attempt_dir / "reply.json", raw_z_comp)
        prom_zc = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
        prom_zc_sha = self.host._publish_reply(req_path, attempt_dir, prom_zc)
        bs_z["jobs"][exec_mid]["reply_sha256"] = prom_zc_sha
        self.save(self.state_path, bs_z)
        with self.assertRaisesRegex(ValueError, "gpuh=None"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # S1 + S3: Bridge missing state fail-closed AND pre_staging labels with no_/not_/errno_ accepted (remote_executed blocked)
        for valid_src in (
            "boden_pre_staging_no_remote_upload_0_gpu",
            "pre_staging_file_not_found_0_gpu",
            "local_staging_reject_errno_28_0_gpu",
        ):
            good_pre_row["history"][-1]["source"] = valid_src
            self.assertTrue(
                self.ctrl.bridge._row_is_verified_zero_cost_pre_staging_failed(good_pre_row, exec_id),
                f"expected S3 valid label accepted: {valid_src}",
            )
        good_pre_row["history"][-1]["source"] = "boden_pre_staging_remote_executed_0_gpu"
        self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_pre_staging_failed(good_pre_row, exec_id))

        # S1: Missing gpt_bridge_state.json MUST fail closed (False) on BOTH pre_staging_failed and cancelled!
        good_pre_row["history"][-1]["source"] = "boden_pre_staging_no_remote_upload_0_gpu"
        saved_bs_bytes = self.state_path.read_bytes()
        try:
            self.state_path.unlink()
            self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_pre_staging_failed(good_pre_row, exec_id))
            cancel_row = {
                "id": "T_S1C", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "cancelled", "reconcile_needed": False, "actual_gpuh": 0.0,
                "attempts": 0, "argv": ["--task", exec_id, "--local-json", "experiments/s1c_none.json"],
                "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}],
            }
            self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(cancel_row, exec_id))
        finally:
            self.state_path.write_bytes(saved_bs_bytes)

        # S2: Mixed manager 0-GPU reopen + monitor ZSE ops-recover MUST NOT lock 0.15 GPUh cap!
        area = self.ctrl.path(self.topic)
        st_s2 = {
            "local_handoff": "h_ops_zse_2",
            "history": [],
            "requests": {},
            "reopened_batches": [
                {"reopen_index": 1, "after_history_len": 0},  # manager 0-GPU reopen (no ops_recovery)
                {
                    "reopen_index": 2, "after_history_len": 0,
                    "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": True},
                },
            ],
            "local_reopens": [
                {"index": 1, "new_handoff_sha256": "h_mgr_1", "approval": {"status": "APPROVED"}, "ops_recovery": None},
                {
                    "index": 2, "new_handoff_sha256": "h_ops_zse_2", "approval": None,
                    "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": True},
                },
            ],
        }
        self.assertEqual(general_local._engineering_sign_streak(st_s2, controller=self.ctrl, area=area), (False, 0.0))
        # Verify 4 trailing ZSE ops_recoveries still hit MAX_CONSECUTIVE_ENG_RETRIES=4 circuit-breaker!
        st_s2_cap4 = dict(st_s2, reopened_batches=[
            {"reopen_index": i + 1, "after_history_len": 0,
             "ops_recovery": {"ops_recovery": True, "mode": "replan", "zero_side_effect_verified": True}}
            for i in range(general_local.MAX_CONSECUTIVE_ENG_RETRIES)
        ])
        streak_n, _ = general_local._trailing_engineering_streak(st_s2_cap4, controller=self.ctrl, area=area)
        self.assertEqual(streak_n, general_local.MAX_CONSECUTIVE_ENG_RETRIES)

        # M3: Multi-slot & topic-level disputed task snapshots (tid@orig_rk / tid@TOPIC) + anti-rebind laundering!
        rk1, rk2, rk0 = f"{self.topic}-exec-0001", f"{self.topic}-exec-0002", f"{self.topic}-exec-0000"
        q_m3 = {
            "version": 1, "next": 5, "tasks": [
                {"id": "T1", "topic": self.topic, "argv_task": rk1, "status": "running", "reconcile_needed": True},
                {"id": "T2", "topic": self.topic, "argv_task": rk2, "status": "running", "reconcile_needed": True},
                {"id": "T3", "topic": self.topic, "codex_general": {"request": rk0}, "status": "done", "reconcile_needed": True},
                {"id": "T4", "topic": self.topic, "status": "running", "reconcile_needed": True},
            ]
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_m3), encoding="utf-8")
        snaps = general_local._disputed_queue_task_ids(self.ctrl, self.topic, [rk1, rk2])
        self.assertEqual(snaps, [f"T1@{rk1}", f"T2@{rk2}", f"T3@{rk0}", "T4@TOPIC"])
        # Verify regex parses encoded snapshots cleanly
        msg_m3 = f"{rk1}: queue_reconcile_required disputed_tasks={','.join(snaps)} | active work"
        m_m3 = general_local._DISPUTED_QUEUE_RE.match(msg_m3)
        self.assertIsNotNone(m_m3)
        self.assertEqual(m_m3.group(1), rk1)
        self.assertEqual(m_m3.group(2), ",".join(snaps))

        # Test M3 end-to-end through real advance() -> ops_recover(): settle T1@rk1, T2@rk2, T3@rk0, T4@TOPIC faithfully vs launder T1->rk0!
        acc_p = area / "m3_acc.json"
        self.save(acc_p, {"opportunities": {"op1": {"state": "open", "reason": "retry"}}})
        acc_ptr = {"path": acc_p.relative_to(self.repo).as_posix(), "sha256": hashlib.sha256(acc_p.read_bytes()).hexdigest()}
        st_m3 = general_local.read_state(area)
        st_m3["batch"] = None
        st_m3["pending_plan"] = None
        st_m3["pending_acceptance"] = None
        st_m3.setdefault("requests", {})[rk0] = {
            "request": f"topics/{self.topic}/prior_{rk0}.md",
            "role": "execution",
            "local_handoff": st_m3.get("local_handoff"),
        }
        st_m3["history"] = [{
            "event": "ev-m3",
            "acceptance": acc_ptr,
            "prepare": {"science": {"opportunities": {"op1": {"state": "open"}}}},
            "continuation": {"decision": "continue", "stage": "stage0"},
            "items": {
                "arm1": {
                    "request": rk1, "status": "reported", "outcome": "infrastructure",
                    "cost": {"gpu_hours": 0.0, "cpu_seconds": 0.0},
                    "contract": {"budget": {"gpu_hours": 0.1, "cpu_seconds": 60}},
                },
                "arm2": {
                    "request": rk2, "status": "reported", "outcome": "infrastructure",
                    "cost": {"gpu_hours": 0.0, "cpu_seconds": 0.0},
                    "contract": {"budget": {"gpu_hours": 0.1, "cpu_seconds": 60}},
                },
            },
        }]
        self.save(area / "state.json", st_m3)
        res_p = area / general_local.RESULT
        if res_p.exists():
            res_p.unlink()
        # Let real can_retry_engineering() capture the multi-slot/cross-request disputed queue rows and publish authentic codex_result.json!
        with self.assertRaises(gb.ResourceCostMismatch) as m3_ctx:
            general_local.can_retry_engineering(self.ctrl, st_m3)
        self.assertIn(f"{rk1}: queue_reconcile_required disputed_tasks={','.join(snaps)} |", str(m3_ctx.exception))
        general_local.publish_result(
            self.ctrl, area, st_m3, "review", str(m3_ctx.exception), review_kind=general_local.REVIEW_KIND_ENGINEERING
        )
        term_m3 = self.terminal()
        self.assertEqual(term_m3["review_kind"], "engineering")
        self.assertIn(f"{rk1}: queue_reconcile_required disputed_tasks={','.join(snaps)} |", term_m3["reason"])

        # Attempt laundering: rebind T1 from rk1 -> rk0 and settle all 4 -> ops_recover MUST REJECT!
        q_launder = {
            "version": 1, "next": 5, "tasks": [
                {"id": "T1", "topic": self.topic, "argv_task": rk0, "status": "cancelled", "reconcile_needed": False,
                 "actual_gpuh": 0.0, "attempts": 0, "argv": ["--task", rk0, "--local-json", "experiments/m3_1.json"],
                 "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
                {"id": "T2", "topic": self.topic, "argv_task": rk2, "status": "cancelled", "reconcile_needed": False,
                 "actual_gpuh": 0.0, "attempts": 0, "argv": ["--task", rk2, "--local-json", "experiments/m3_2.json"],
                 "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
                {"id": "T3", "topic": self.topic, "codex_general": {"request": rk0}, "status": "cancelled", "reconcile_needed": False,
                 "actual_gpuh": 0.0, "attempts": 0, "argv": ["--task", rk0, "--local-json", "experiments/m3_3.json"],
                 "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
                {"id": "T4", "topic": self.topic, "status": "cancelled", "reconcile_needed": False,
                 "actual_gpuh": 0.0, "attempts": 0, "argv": ["--local-json", "experiments/m3_4.json"],
                 "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
            ]
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_launder), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "unbound, rebound, or not affirmatively settled"):
                self.ctrl.ops_recover(self.topic, self.due, "m3 launder check")

        # Faithful settlement: keep T1@rk1, T2@rk2, T3@rk0, T4@TOPIC intact -> ops_recover MUST SUCCEED!
        q_launder["tasks"][0]["argv_task"] = rk1
        q_launder["tasks"][0]["argv"] = ["--task", rk1, "--local-json", "experiments/m3_1.json"]
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_launder), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            rec_m3 = self.ctrl.ops_recover(self.topic, self.due, "m3 faithful multi-slot recovery")
        self.assertTrue(rec_m3["ops_recovery"])
        self.assertEqual(rec_m3["mode"], "replan_after_queue_reconcile")

        # R6-P1-3: '@' in task id or whitespace-only task id MUST encode UNPARSEABLE@CONFLICT (never NONE!)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [
                {"id": "T1@prior", "topic": self.topic, "argv_task": rk1, "status": "running", "reconcile_needed": True},
                {"id": "   ", "topic": self.topic, "argv_task": rk1, "status": "running", "reconcile_needed": True},
            ]
        }), encoding="utf-8")
        self.assertEqual(general_local._disputed_queue_task_ids(self.ctrl, self.topic, rk1), ["UNPARSEABLE@CONFLICT"])

    def test_pr142_r7_r2_m1_m2_m3_m4_and_sf_regressions(self):
        """PR #142 R7 regressions covering remote R2-M1..M4 + SF-1..SF-4 end-to-end."""
        import os
        import general_bridge as gb
        import general_local

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]
        attempt_dir = req_path.parent / "attempts" / att_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        mon_cid = "mon-cid-r7"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # ------------------------------------------------------------------
        # R2-M1: Custom --task stage0a_probe + --note <rk> with positive GPUh
        # MUST NOT be skipped on gpuh=0.0 receipt; foreign standard Bridge rk
        # with note referencing <rk> MUST NOT false-match.
        # ------------------------------------------------------------------
        custom_slug_paid = {
            "id": "T_M1_PAID", "topic": self.topic,
            "argv_task": "stage0a_probe", "note": f"handoff {exec_id}",
            "status": "done", "reconcile_needed": False, "actual_gpuh": 2.5,
            "attempts": 1, "argv": ["--task", "stage0a_probe", "--local-json", "experiments/m1_paid.json"],
            "attempt_records": [{"attempt": 1, "rc": 0, "wall_s": 9000.0}],
        }
        foreign_std_rk = "NV99-01-general-execution-0001-deadbeef01"
        foreign_std_row = {
            "id": "T_M1_FOR", "topic": "NV99-01",
            "argv_task": foreign_std_rk, "note": f"replaces {exec_id}",
            "status": "done", "reconcile_needed": False, "actual_gpuh": 3.0,
        }
        self.assertTrue(gb.queue_row_belongs_to(custom_slug_paid, exec_id))
        self.assertFalse(gb.queue_row_belongs_to(foreign_std_row, exec_id))

        zero_reply = {
            "id": exec_id, "verdict": "DONE", "gpuh": 0.0,
            "summary": "claimed zero gpu", "findings": [], "artifacts": [], "next": [],
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "infrastructure", "artifacts": [], "cpu_seconds": 5.0, "findings": [],
            },
        }
        self.save(attempt_dir / "reply.json", zero_reply)
        prom_z0 = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
        prom_z0_sha = self.host._publish_reply(req_path, attempt_dir, prom_z0)
        bs_m1 = self.host._state()
        bs_m1["by_request_key"][exec_id].update(status="reconcile_needed", verdict="DONE", actual_gpuh=0.0)
        bs_m1["jobs"][exec_mid].update(
            status="reconcile_needed", verdict="DONE", actual_gpuh=0.0,
            pid=None, worker_pid=None, reply_sha256=prom_z0_sha,
        )
        self.save(self.state_path, bs_m1)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [custom_slug_paid, foreign_std_row]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "unverified or non-zero GPU tasks"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # Remove custom_slug_paid, leaving only foreign_std_row -> zero-cost precheck & reconcile succeed AND write job["actual_gpuh"]=0.0 (SF-4)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [foreign_std_row]}), encoding="utf-8"
        )
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # SF-2: mismatched or missing Bridge attempt_id against codex_general.attempt MUST fail closed!
        bs_sf2 = self.host._state()
        saved_att = bs_sf2["by_request_key"][exec_id]["attempt_id"]
        bs_sf2["by_request_key"][exec_id]["attempt_id"] = ""
        bs_sf2["jobs"][exec_mid]["attempt_id"] = ""
        self.save(self.state_path, bs_sf2)
        cancel_sf2 = {
            "id": "T_SF2", "topic": self.topic, "argv_task": exec_id,
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            "status": "cancelled", "reconcile_needed": False, "actual_gpuh": 0.0,
            "attempts": 0, "argv": ["--task", exec_id, "--local-json", "experiments/sf2.json"],
            "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 4, "tasks": [cancel_sf2]}), encoding="utf-8"
        )
        req_path.with_name("reply.json").unlink()
        (attempt_dir / "reply.json").unlink()
        bs_sf2["jobs"][exec_mid].pop("reply_sha256", None)
        self.save(self.state_path, bs_sf2)
        with self.assertRaisesRegex(ValueError, "unknown actual_gpuh|no zero-cost proof|unverified"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # Restore attempt_id and verify SF-4 job["actual_gpuh"]=0.0 on reconcile_zero_cost_archived_requests
        bs_sf2["by_request_key"][exec_id]["attempt_id"] = saved_att
        bs_sf2["jobs"][exec_mid]["attempt_id"] = saved_att
        bs_sf2["jobs"][exec_mid]["actual_gpuh"] = None
        bs_sf2["by_request_key"][exec_id]["actual_gpuh"] = None
        self.save(self.state_path, bs_sf2)
        self.host.reconcile_zero_cost_archived_requests([exec_id], "sf4_check", allow_unknown_without_reply=True)
        bs_after_sf4 = self.host._state()
        self.assertEqual(bs_after_sf4["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertEqual(bs_after_sf4["jobs"][exec_mid]["actual_gpuh"], 0.0)

        # ------------------------------------------------------------------
        # R2-M3 + SF-1: Non-null under-reported reply.json (gpuh=0.05, cpu=12.0)
        # vs actual 0.20 GPUh (wall_s=720.0, cpu=35.0) -> tick/collect triggers
        # ResourceCostMismatch -> reconcile_needed -> reconcile-harvest (--science
        # and infra) -> collect-harvest / reconcile WITHOUT deadlock!
        # ------------------------------------------------------------------
        harvest_p = self.repo / claimed["workdir"] / "m3_sci.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw_sci = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "wall_seconds": 720.0, "cpu_seconds": 35.0, "results": {"acc": 0.88},
        }).encode("utf-8")
        harvest_p.write_bytes(raw_sci)
        sha_sci = hashlib.sha256(raw_sci).hexdigest()
        under_reply_sci = {
            "id": exec_id, "verdict": "DONE", "gpuh": 0.05,
            "summary": "underreported cost reply", "findings": [], "artifacts": [], "next": [],
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "completed",
                "artifacts": [{"path": harvest_p.relative_to(self.repo).as_posix(), "sha256": sha_sci}],
                "cpu_seconds": 12.0,
                "findings": [f"{harvest_p.relative_to(self.repo).as_posix()}#acc 0.88"],
            },
        }
        self.save(attempt_dir / "reply.json", under_reply_sci)
        prom_u = self.host._valid_attempt_reply(attempt_dir, job["contract"], att_id)
        prom_u_sha = self.host._publish_reply(req_path, attempt_dir, prom_u)
        bs_u = self.host._state()
        bs_u["by_request_key"][exec_id].update(status="done", verdict="DONE", actual_gpuh=0.05)
        bs_u["jobs"][exec_mid].update(
            status="done", verdict="DONE", rc=0, actual_gpuh=0.05,
            pid=None, worker_pid=None, local_receipt=True, reply_sha256=prom_u_sha,
        )
        bs_u["by_request_key"][exec_id].pop("zero_side_effect_archived", None)
        bs_u["jobs"][exec_mid].pop("zero_side_effect_archived", None)
        self.save(self.state_path, bs_u)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 5, "tasks": [{
                "id": "T_M3_SCI", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1,
                "result_sha256": sha_sci,
                "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 720.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")
        # Real tick() -> collect() detects cost mismatch (0.05 < 0.20) -> mark_unknown_cost -> reconcile_needed!
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.host._state()["by_request_key"][exec_id]["status"], "reconcile_needed")
        # Now reconcile-harvest --science --apply succeeds and settles 0.20 GPUh / 35.0s CPU!
        settled_m3_sci = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertAlmostEqual(settled_m3_sci["proof"]["actual_gpuh"], 0.20, places=6)
        self.assertAlmostEqual(settled_m3_sci["proof"]["cpu_seconds"], 35.0, places=6)
        # Complete end-to-end science collect-harvest on underreported non-null reply, then snapshot-restore for infra branch!
        area_m3 = self.ctrl.path(self.topic)
        saved_topic_state_m3 = (area_m3 / "state.json").read_bytes()
        saved_result_m3 = (area_m3 / general_local.RESULT).read_bytes() if (area_m3 / general_local.RESULT).exists() else None
        with mock.patch.dict(os.environ, mon_env):
            col_m3_sci = self.ctrl.collect_harvest(self.topic, exec_id)
        self.assertEqual(col_m3_sci["outcome"], "completed")
        self.assertAlmostEqual(col_m3_sci["spent"]["gpu_hours"], 0.20, places=6)
        self.assertAlmostEqual(col_m3_sci["spent"]["cpu_seconds"], 35.0, places=6)
        (area_m3 / "state.json").write_bytes(saved_topic_state_m3)
        if saved_result_m3 is not None:
            (area_m3 / general_local.RESULT).write_bytes(saved_result_m3)
        h_rec_p = attempt_dir / "harvest-receipt.json"
        if h_rec_p.exists():
            h_rec_p.unlink()

        # Also verify infra branch with misreported completed non-null reply + failed 0.20 GPUh queue task,
        # PLUS SF-1 tamper check on unpromoted isolated reply SHA!
        bs_m3_inf = self.host._state()
        bs_m3_inf["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        bs_m3_inf["by_request_key"][exec_id].pop("reconciled_science_harvest", None)
        bs_m3_inf["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-1, actual_gpuh=None)
        bs_m3_inf["jobs"][exec_mid].pop("reply_sha256", None)
        bs_m3_inf["jobs"][exec_mid].pop("reconciled_science_harvest", None)
        self.save(self.state_path, bs_m3_inf)
        req_path.with_name("reply.json").unlink()
        # Keep only unpromoted isolated reply with non-null gpuh=0.05, cpu=12.0, outcome="completed" while queue task FAILED
        # WITH pre-existing LOWER actual_gpuh=0.05 < verified 0.20 (P1-4 & P1-02 apply increase!) AND custom argv_task="stage0a_probe" + note=exec_id (P1-3)!
        self.save(attempt_dir / "reply.json", under_reply_sci)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 6, "tasks": [{
                "id": "T_M3_INF", "topic": self.topic, "argv_task": "stage0a_probe",
                "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                "actual_gpuh": 0.05,
                "argv": ["--task", "stage0a_probe", "--local-json", "experiments/m3_inf_none.json"],
                "attempt_records": [{"attempt": 1, "wall_s": 720.0, "rc": 1}], "note": f"handoff {exec_id}",
            }],
        }), encoding="utf-8")
        settled_m3_inf = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertAlmostEqual(settled_m3_inf["proof"]["actual_gpuh"], 0.20, places=6)
        self.assertTrue(settled_m3_inf["proof"].get("verified_attempt_reply_sha256"))
        # SF-1 / P1-7: Tampering isolated reply.json in the window before G reconcile OR direct ops_recover MUST be rejected!
        tampered_iso = dict(under_reply_sci, gpuh=0.01)
        self.save(attempt_dir / "reply.json", tampered_iso)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "unverified or complete-cost reply.json"):
                self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
            with self.assertRaisesRegex(ValueError, "unverified or complete-cost reply.json"):
                self.ctrl.ops_recover(self.topic, self.due, "p1-7 direct ops_recover tamper check")
        # Restore authentic isolated reply -> G reconcile succeeds!
        self.save(attempt_dir / "reply.json", under_reply_sci)
        with mock.patch.dict(os.environ, mon_env):
            rec_inf_out = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        self.assertAlmostEqual(rec_inf_out["harvest_reconcile"]["actual_gpuh"], 0.20, places=6)

        # ------------------------------------------------------------------
        # R2-M4 + SF-3: Real _finish_local(rc=-1) on unpromoted OK/DONE+gpuh=None
        # AND truncated (incl. mid-UTF-8) isolated reply.json MUST NOT deadlock,
        # AND pure CPU-only missing gpu_tasks.json MUST pass (SF-3)!
        # ------------------------------------------------------------------
        bs_m4 = self.host._state()
        orig_job_contract = json.loads(json.dumps(bs_m4["jobs"][exec_mid]["contract"]))
        cpu_contract = dict(orig_job_contract, allow_gpu=False, network_access=False, budget_gpuh=0)
        bs_m4["jobs"][exec_mid].update(
            status="running", verdict=None, rc=None, actual_gpuh=None,
            worker_pid=4242, pid=4242, contract=cpu_contract,
        )
        bs_m4["jobs"][exec_mid].pop("reply_sha256", None)
        bs_m4["jobs"][exec_mid].pop("reconciled_harvest", None)
        bs_m4["by_request_key"][exec_id].update(
            status="running", verdict=None, actual_gpuh=None, budget_gpuh=0,
        )
        bs_m4["by_request_key"][exec_id].pop("reconciled_harvest", None)
        self.save(self.state_path, bs_m4)
        if req_path.with_name("reply.json").exists():
            req_path.with_name("reply.json").unlink()
        raw_m4_done = {
            "id": exec_id, "verdict": "DONE", "gpuh": None,
            "summary": "unpromoted DONE before rc=-1", "findings": [], "artifacts": [], "next": [],
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"], "token": claimed["token"],
                "outcome": "infrastructure", "artifacts": [], "cpu_seconds": 9.5, "findings": [],
            },
        }
        self.save(attempt_dir / "reply.json", raw_m4_done)
        # Call REAL _finish_local(rc=-1): sets row/job verdict="BLOCKED", status="reconcile_needed", NO parent reply!
        self.host._finish_local(exec_mid, bs_m4["jobs"][exec_mid], -1, "simulated SIGKILL")
        bs_after_fl = self.host._state()
        self.assertEqual(bs_after_fl["by_request_key"][exec_id]["status"], "reconcile_needed")
        self.assertEqual(bs_after_fl["by_request_key"][exec_id]["verdict"], "BLOCKED")
        self.assertFalse(req_path.with_name("reply.json").exists())
        # SF-3: Delete gpu_tasks.json completely -> pure CPU-only attempt with DONE+gpuh=None MUST still pass zero-cost precheck!
        qfile = self.state_path.parent / "gpu_tasks.json"
        if qfile.exists():
            qfile.unlink()
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # Truncated mid-UTF-8 isolated reply.json with rc=-1 MUST NOT deadlock zero-cost OR end-to-end infra reconcile-harvest -> G reconcile!
        trunc_bytes = '{"id":"'.encode("utf-8") + exec_id.encode("utf-8") + '","summary":"中文'.encode("utf-8")[:-1]
        (attempt_dir / "reply.json").write_bytes(trunc_bytes)
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # P1-03/P1-04: Non-EOF garbage tail bytes, irreparable RFC JSON prefixes, duplicate-key prefix,
        # AND positive gpuh or positive cpu_seconds or foreign identity in truncated reply MUST BE REJECTED!
        for bad_trunc in (
            b'{"gpuh":3.5}\xff',
            b'{"gpuh":3.5,"gpuh":0,',
            b'{"gpuh":3.5,"summary":"ok',
            b'{"id":"x","gpuh":0',  # cut mid-number at EOF -> unsafe for zero-cost!
            b'{"x":01',
            b'{"x":.5',
            b'{"x":tru ',
            b'{"x":\xe2',
            b'{"x":NaN,',
            b'{"general":{"cpu_seconds":7200},"x":',
            b'\x0b{"x":',
            b'{"x":"\\\xe2',
            b'{"x":"\\u1\xe2',
            b'{"gpuh"',
            b'{"general":{"cpu_seconds"',
            b'{"id":"FOREIGN-REQ","summary":"ok',
            b'{"id":true',
            b'{"general":{"role":false',
            b'{"id":null',
            b'{"general":{"outcome":nu',
            b'{"general":nu',
            b'{"general":null,',
            ('{"id":"' + exec_id[:4]).encode("utf-8") + b'\xe2',
        ):
            (attempt_dir / "reply.json").write_bytes(bad_trunc)
            with self.assertRaisesRegex(ValueError, "unreadable original reply"):
                self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # P1-04: Harvest path MUST preserve already-completed positive gpuh=3.5 & cpu_seconds=7200 from authentic truncated reply,
        #        AND MUST REJECT truncated reply with foreign id or mismatched packet_sha256!
        (attempt_dir / "reply.json").write_bytes(
            ('{"id":"' + exec_id + '","gpuh":3.5,"general":{"cpu_seconds":7200},"x":').encode("utf-8")
        )
        qfile.write_text(json.dumps({
            "version": 1, "next": 7, "tasks": [{
                "id": "T_M4_TRUNC", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                "argv": ["--task", exec_id, "--local-json", "experiments/m4_trunc.json"],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 1}], "note": exec_id,
            }],
        }), encoding="utf-8")
        dry_trunc_pos = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        self.assertAlmostEqual(dry_trunc_pos["proof"]["actual_gpuh"], 3.5, places=6)
        self.assertAlmostEqual(dry_trunc_pos["proof"]["cpu_seconds"], 7200.0, places=6)
        # P1-03 & P1-04: Irreparable JSON prefixes & foreign-id/wrong-packet truncated replies MUST be rejected on harvest path!
        for bad_h_trunc in (
            b'{"x":01', b'{"x":.5', b'{"x":tru ', b'{"x":\xe2', b'{"x":NaN,',
            b'\x0b{"x":', b'{"x":"\\\xe2', b'{"x":"\\u1\xe2', b'{"gpuh"', b'{"general":{"cpu_seconds"',
            b'{"id":"FOREIGN-REQ","gpuh":3.5,"general":{"cpu_seconds":7200},"x":',
            b'{"id":true',
            b'{"general":{"role":false',
            ('{"id":"' + exec_id + '","general":{"packet_sha256":"' + ("0" * 64) + '"},"x":').encode("utf-8"),
        ):
            (attempt_dir / "reply.json").write_bytes(bad_h_trunc)
            with self.assertRaisesRegex(ValueError, "does not qualify for null-cost override"):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        # P1-01: Conflicting authoritative identities (EVEN alongside a valid row!) MUST block partial settlement!
        (attempt_dir / "reply.json").write_bytes(trunc_bytes)
        qfile.write_text(json.dumps({
            "version": 1, "next": 10, "tasks": [
                {
                    "id": "T_P101_VALID", "topic": self.topic, "argv_task": exec_id,
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                    "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                    "argv": ["--task", exec_id, "--local-json", "experiments/p101_ok.json"],
                    "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 1}], "note": exec_id,
                },
                {
                    "id": "T_P101_CONFLICT", "topic": self.topic, "argv_task": "other-req-b",
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                    "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                    "argv": ["--task", "other-req-b", "--local-json", "experiments/p101.json"],
                    "attempt_records": [{"attempt": 1, "wall_s": 720.0, "rc": 1}], "note": exec_id,
                },
            ],
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "conflicting authoritative queue task"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        # P1-07: Failed row carrying non-empty result_sha256 with MISSING harvest file MUST be refused (no empty-SHA downgrade)!
        qfile.write_text(json.dumps({
            "version": 1, "next": 10, "tasks": [{
                "id": "T_P107_MISS", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                "result_sha256": "a" * 64,
                "argv": ["--task", exec_id, "--local-json", "experiments/missing_sha_bound.json"],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 1}], "note": exec_id,
            }],
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "harvest file missing"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        # P1-02: Duplicate "tasks" keys in gpu_tasks.json MUST be rejected by zero-cost archival!
        qfile.write_text(
            '{"version":1,"next":2,"tasks":[{"id":"T_DUPQ","argv_task":"' + exec_id
            + '","status":"failed","actual_gpuh":2.5}],"tasks":[]}',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unknown actual_gpuh|no zero-cost proof|unverified"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # P2-01: Custom-slug never-dispatched zero-cost cancellation MUST be accepted symmetrically by BOTH controller & host!
        custom_cancel_row = {
            "id": "T_P201_C", "topic": self.topic, "argv_task": "stage0a_probe", "note": f"handoff {exec_id}",
            "status": "cancelled", "reconcile_needed": False, "actual_gpuh": 0.0, "attempts": 0,
            "argv": ["--task", "stage0a_probe", "--local-json", "experiments/p201_c.json"],
            "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        qfile.write_text(json.dumps({"version": 1, "next": 11, "tasks": [custom_cancel_row]}), encoding="utf-8")
        self.assertTrue(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(custom_cancel_row, exec_id))
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # P1-05: Duplicate-key harvest JSON MUST be rejected (cannot downgrade completed+metrics to failed+low cost)!
        dup_harv_p = self.repo / claimed["workdir"] / "dup_harvest.json"
        dup_harv_raw = (
            b'{"request":"' + exec_id.encode("utf-8")
            + b'","status":"completed","status":"failed","metrics":{"sr":0.9},"metrics":{},'
            + b'"wall_seconds":3600,"wall_seconds":3.6,"cpu_seconds":7200,"cpu_seconds":0}'
        )
        dup_harv_p.write_bytes(dup_harv_raw)
        dup_harv_sha = hashlib.sha256(dup_harv_raw).hexdigest()
        (attempt_dir / "reply.json").write_bytes(trunc_bytes)
        qfile.write_text(json.dumps({
            "version": 1, "next": 8, "tasks": [{
                "id": "T_P105_DUP", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "done", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 0,
                "result_sha256": dup_harv_sha,
                "argv": ["--task", exec_id, "--local-json", dup_harv_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 10.0, "rc": 0}], "note": exec_id,
            }],
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        # Restore valid T_M4_TRUNC queue row for end-to-end apply + G reconcile!
        qfile.write_text(json.dumps({
            "version": 1, "next": 7, "tasks": [{
                "id": "T_M4_TRUNC", "topic": self.topic, "argv_task": exec_id,
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                "status": "failed", "node": "l40s-1", "reconcile_needed": False, "attempts": 1, "rc": 1,
                "argv": ["--task", exec_id, "--local-json", "experiments/m4_trunc.json"],
                "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 1}], "note": exec_id,
            }],
        }), encoding="utf-8")
        # Restore authentic contract before end-to-end GPU reconcile-harvest -> G reconcile on truncated isolated reply!
        bs_m4_rest = self.host._state()
        bs_m4_rest["jobs"][exec_mid]["contract"] = orig_job_contract
        bs_m4_rest["by_request_key"][exec_id]["budget_gpuh"] = orig_job_contract["budget_gpuh"]
        self.save(self.state_path, bs_m4_rest)
        area_m4 = self.ctrl.path(self.topic)
        (area_m4 / "state.json").write_bytes(saved_topic_state_m3)
        if saved_result_m3 is not None:
            (area_m4 / general_local.RESULT).write_bytes(saved_result_m3)
        applied_trunc = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertAlmostEqual(applied_trunc["proof"]["actual_gpuh"], 0.10, places=6)
        self.assertTrue(applied_trunc["proof"].get("ignored_truncated_attempt_reply_sha256"))
        with mock.patch.dict(os.environ, mon_env):
            rec_trunc_out = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        self.assertAlmostEqual(rec_trunc_out["harvest_reconcile"]["actual_gpuh"], 0.10, places=6)
        # P1-6: Mismatched packet_sha256 MUST fail host zero-cost precheck AND controller CPU booking (no silent CPU loss)!
        bs_pkt = self.host._state()
        bs_pkt["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None, budget_gpuh=0)
        bs_pkt["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None, contract=cpu_contract)
        self.save(self.state_path, bs_pkt)
        self.save(attempt_dir / "reply.json", dict(
            raw_m4_done,
            general=dict(raw_m4_done["general"], packet_sha256="0" * 64, cpu_seconds=123.0),
        ))
        if qfile.exists():
            qfile.unlink()
        with self.assertRaisesRegex(ValueError, "gpuh=None"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        # Contrast: duplicate JSON keys in unpromoted isolated reply MUST STILL be rejected (never treated as truncated)!
        (attempt_dir / "reply.json").write_text('{"id":"x","id":"' + exec_id + '","gpuh":null}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)

        # ------------------------------------------------------------------
        # R2-M2 + SF-4:
        # 1) Multi-slot terminal failed T1@rk1 + T2@rk2 BOTH captured in single snapshot;
        # 2) T3@rk0 (registered prior request, 0.0 accounted) & T4@TOPIC settled as done+1.5 GPUh MUST be refused;
        # 3) Pure note-bound pre-staging failed row encodes as T_NOTE@rk1 and recovers cleanly;
        # 4) Corrupted/non-dict gpu_tasks.json -> UNPARSEABLE@CONFLICT (never NONE);
        # 5) _book_archived_zero_gpu_cpu_seconds ignores stale attempt / wrong evidence_digest receipts.
        # ------------------------------------------------------------------
        area = self.ctrl.path(self.topic)
        import plan_strategy as _ps
        _stop_p = _ps.hold_dir(area, self.topic) / "stop.json"
        if _stop_p.exists():
            _stop_p.unlink()
        acc_p = area / "r7_m2_acc.json"
        self.save(acc_p, {"opportunities": {"op1": {"state": "open", "reason": "retry"}}})
        acc_ptr = {"path": acc_p.relative_to(self.repo).as_posix(), "sha256": hashlib.sha256(acc_p.read_bytes()).hexdigest()}
        rk1, rk2, rk0 = f"{self.topic}-exec-0011", f"{self.topic}-exec-0012", f"{self.topic}-exec-0010"
        st_m2 = general_local.read_state(area)
        st_m2["batch"] = None
        st_m2["pending_plan"] = None
        st_m2["pending_acceptance"] = None
        st_m2["spent"] = {"gpu_hours": 0.0, "cpu_seconds": 0.0}
        st_m2["reopened_batches"] = []
        st_m2["local_reopens"] = []
        st_m2.setdefault("requests", {})[rk0] = {
            "request": f"topics/{self.topic}/prior_{rk0}.md",
            "role": "execution",
            "local_handoff": st_m2.get("local_handoff"),
        }
        st_m2["history"] = [{
            "event": "ev-r7-m2",
            "acceptance": acc_ptr,
            "prepare": {"science": {"opportunities": {"op1": {"state": "open"}}}},
            "continuation": {"decision": "continue", "stage": "stage0"},
            "items": {
                "arm1": {
                    "request": rk1, "status": "reported", "outcome": "infrastructure",
                    "cost": {"gpu_hours": 0.0, "cpu_seconds": 0.0},
                    "contract": {"budget": {"gpu_hours": 0.1, "cpu_seconds": 60}},
                },
                "arm2": {
                    "request": rk2, "status": "reported", "outcome": "infrastructure",
                    "cost": {"gpu_hours": 0.0, "cpu_seconds": 0.0},
                    "contract": {"budget": {"gpu_hours": 0.1, "cpu_seconds": 60}},
                },
            },
        }]
        self.save(area / "state.json", st_m2)

        # SF-4: Corrupt / non-dict tasks -> UNPARSEABLE@CONFLICT (never None/NONE)
        qfile.write_text("{corrupt", encoding="utf-8")
        self.assertEqual(general_local._disputed_queue_task_ids(self.ctrl, self.topic, [rk1, rk2]), ["UNPARSEABLE@CONFLICT"])
        qfile.write_text(json.dumps({"version": 1, "next": 2, "tasks": [None]}), encoding="utf-8")
        self.assertEqual(general_local._disputed_queue_task_ids(self.ctrl, self.topic, [rk1, rk2]), ["UNPARSEABLE@CONFLICT"])

        # Multi-slot terminal failed T1@rk1 + T2@rk2 + active T3@rk0 + T4@TOPIC + note-only T_NOTE
        qfile.write_text(json.dumps({
            "version": 1, "next": 10, "tasks": [
                {"id": "T1", "topic": self.topic, "argv_task": rk1, "status": "failed", "reconcile_needed": False, "actual_gpuh": 0.5},
                {"id": "T2", "topic": self.topic, "argv_task": rk2, "status": "failed", "reconcile_needed": False, "actual_gpuh": 0.5},
                {"id": "T3", "topic": self.topic, "codex_general": {"request": rk0}, "status": "done", "reconcile_needed": True},
                {"id": "T4", "topic": self.topic, "status": "running", "reconcile_needed": True},
                {"id": "T_NOTE", "topic": self.topic, "note": f"pre-staging {rk1}", "status": "failed", "reconcile_needed": False, "actual_gpuh": 0.0},
            ],
        }), encoding="utf-8")
        with self.assertRaises(gb.ResourceCostMismatch) as m2_ctx:
            general_local.can_retry_engineering(self.ctrl, st_m2)
        m2_reason = str(m2_ctx.exception)
        # MUST capture BOTH T1@rk1 AND T2@rk2 (plus T3@rk0, T4@TOPIC, T_NOTE@rk1)!
        self.assertIn(f"disputed_tasks=T1@{rk1},T2@{rk2},T3@{rk0},T4@TOPIC,T_NOTE@{rk1} |", m2_reason)
        if (area / general_local.RESULT).exists():
            (area / general_local.RESULT).unlink()
        general_local.publish_result(
            self.ctrl, area, st_m2, "review", m2_reason, review_kind=general_local.REVIEW_KIND_ENGINEERING
        )

        def _base_zero_cancel(tid, rk_bind=None):
            row = {
                "id": tid, "topic": self.topic, "status": "cancelled", "reconcile_needed": False,
                "actual_gpuh": 0.0, "attempts": 0, "attempt_records": [],
                "history": [{"ev": "cancel", "confirmed_stopped": True}],
            }
            if rk_bind:
                row["argv_task"] = rk_bind
                row["argv"] = ["--task", rk_bind, "--local-json", f"experiments/{tid}.json"]
            else:
                row["argv"] = ["--local-json", f"experiments/{tid}.json"]
            return row

        # Attempt 1: T4@TOPIC settled as done + 1.5 GPUh -> ops_recover MUST REFUSE!
        q_bad_t4 = [
            _base_zero_cancel("T1", rk1), _base_zero_cancel("T2", rk2), _base_zero_cancel("T3", rk0),
            {"id": "T4", "topic": self.topic, "status": "done", "reconcile_needed": False, "actual_gpuh": 1.5,
             "argv": ["--local-json", "experiments/T4.json"]},
            _base_zero_cancel("T_NOTE", rk1),
        ]
        qfile.write_text(json.dumps({"version": 1, "next": 10, "tasks": q_bad_t4}), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "topic-level disputed GPU task T4"):
                self.ctrl.ops_recover(self.topic, self.due, "bad t4 paid")

        # Attempt 2: T3@rk0 settled as done + 1.5 GPUh (unaccounted in state!) -> ops_recover MUST REFUSE!
        q_bad_t3 = [
            _base_zero_cancel("T1", rk1), _base_zero_cancel("T2", rk2),
            {"id": "T3", "topic": self.topic, "codex_general": {"request": rk0}, "status": "done",
             "reconcile_needed": False, "actual_gpuh": 1.5, "argv": ["--task", rk0, "--local-json", "experiments/T3.json"]},
            _base_zero_cancel("T4", None),
            _base_zero_cancel("T_NOTE", rk1),
        ]
        qfile.write_text(json.dumps({"version": 1, "next": 10, "tasks": q_bad_t3}), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, f"prior request {rk0}"):
                self.ctrl.ops_recover(self.topic, self.due, "bad t3 paid")

        # Attempt 3a: Keep T_NOTE strictly note-only (no argv_task/codex_general) as zero-cost cancelled + T3@rk0 paid 0.12 already booked in reopened_batches dict!
        st_m2_paid_hist = general_local.read_state(area)
        st_m2_paid_hist["reopened_batches"] = [{
            "reopen_index": 1, "after_history_len": 0, "batch": {"items": {}},
            "reconciled_actual_costs": {
                rk0: {"actual_gpuh": 0.12, "cpu_seconds": 30.0, "task_ids": ["T3"], "harvest_status": "infrastructure"}
            },
        }]
        self.save(area / "state.json", st_m2_paid_hist)
        t_note_pure_cancel = {
            "id": "T_NOTE", "topic": self.topic, "note": f"pre-staging {rk1}",
            "status": "cancelled", "reconcile_needed": False, "actual_gpuh": 0.0, "attempts": 0,
            "argv": ["--local-json", "experiments/t_note_pure.json"], "attempt_records": [],
            "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        t3_paid_012 = {
            "id": "T3", "topic": self.topic, "codex_general": {"request": rk0},
            "status": "failed", "reconcile_needed": False, "actual_gpuh": 0.12, "attempts": 1, "rc": 1,
            "argv": ["--task", rk0, "--local-json", "experiments/T3_paid.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 432.0}], "history": [],
        }
        qfile.write_text(json.dumps({"version": 1, "next": 10, "tasks": [
            _base_zero_cancel("T1", rk1), _base_zero_cancel("T2", rk2), t3_paid_012, _base_zero_cancel("T4", None), t_note_pure_cancel,
        ]}), encoding="utf-8")
        saved_m2_st = (area / "state.json").read_bytes()
        saved_m2_res = (area / general_local.RESULT).read_bytes()
        saved_m2_ho = (area / general_local.HANDOFF).read_bytes()
        with mock.patch.dict(os.environ, mon_env):
            rec_m2_pure = self.ctrl.ops_recover(self.topic, self.due, "r7 pure note + booked 0.12 dict recovery")
        self.assertTrue(rec_m2_pure["ops_recovery"])
        self.assertEqual(rec_m2_pure["mode"], "replan_after_queue_reconcile")
        # Restore state/result/handoff & clean Attempt 3a's generated reopen/plan artifacts to also verify Attempt 3b!
        import shutil
        st_after_3a = general_local.read_state(area)
        plan_3a = st_after_3a.get("pending_plan")
        if plan_3a and plan_3a in (st_after_3a.get("requests") or {}):
            p3a_dir = (self.repo / st_after_3a["requests"][plan_3a]["request"]).parent
            if p3a_dir.exists():
                shutil.rmtree(p3a_dir)
        reopens_dir = area / "reopens"
        if reopens_dir.exists():
            shutil.rmtree(reopens_dir)
        (area / "state.json").write_bytes(saved_m2_st)
        (area / general_local.RESULT).write_bytes(saved_m2_res)
        (area / general_local.HANDOFF).write_bytes(saved_m2_ho)
        st_m2_zero_hist = general_local.read_state(area)
        st_m2_zero_hist["reopened_batches"] = []
        self.save(area / "state.json", st_m2_zero_hist)

        # Attempt 3b: Faithful zero-cost settlement (including T_NOTE bound to rk1 with monitor pre-staging failed proof!)
        att_rk1 = "a1_12345678"
        bs_rk1 = self.host._state()
        bs_rk1["by_request_key"][rk1] = {"attempt_id": att_rk1, "primary_mail": f"local-{rk1}"}
        bs_rk1["jobs"][f"local-{rk1}"] = {"attempt_id": att_rk1}
        self.save(self.state_path, bs_rk1)
        t_note_settled = {
            "id": "T_NOTE", "topic": self.topic, "argv_task": rk1,
            "codex_general": {"topic": self.topic, "request": rk1, "attempt": att_rk1},
            "status": "failed", "reconcile_needed": False, "rc": 1, "actual_gpuh": 0.0,
            "attempts": 1, "argv": ["--task", rk1, "--local-json", "experiments/t_note.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 2.0, "cost_source": "queue_wall_clock"}],
            "history": [
                {"ev": "dispatch"}, {"ev": "exit", "rc": 1},
                {"ev": "backfill_actual_gpuh", "by": "monitor", "actual_gpuh": 0.0,
                 "source": "boden_pre_staging_no_remote_upload_0_gpu"},
            ],
        }
        q_ok_all = [
            _base_zero_cancel("T1", rk1), _base_zero_cancel("T2", rk2),
            _base_zero_cancel("T3", rk0), _base_zero_cancel("T4", None), t_note_settled,
        ]
        qfile.write_text(json.dumps({"version": 1, "next": 10, "tasks": q_ok_all}), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            rec_m2_ok = self.ctrl.ops_recover(self.topic, self.due, "r7 faithful multi-slot + note recovery")
        self.assertTrue(rec_m2_ok["ops_recovery"])
        self.assertEqual(rec_m2_ok["mode"], "replan_after_queue_reconcile")

        # P1-06 (R7-6): Non-resumed prior attempt (3600s) + verified final 12s -> min 1.003333 GPUh MUST reject 0.01 GPUh on BOTH ensure_gpu_available & verify_collected_gpu_cost!
        short_final_p = self.repo / "experiments" / "p106_short_final.json"
        short_final_p.parent.mkdir(parents=True, exist_ok=True)
        short_final_raw = json.dumps({"status": "completed", "request": rk0, "wall_seconds": 12.0}).encode("utf-8")
        short_final_p.write_bytes(short_final_raw)
        short_final_sha = hashlib.sha256(short_final_raw).hexdigest()
        qfile.write_text(json.dumps({"version": 1, "next": 14, "tasks": [{
            "id": "T_P106_PRIOR", "topic": self.topic, "argv_task": rk0, "status": "done",
            "reconcile_needed": False, "actual_gpuh": 0.01, "attempts": 2, "rc": 0,
            "result_sha256": short_final_sha,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_short_final.json"],
            "attempt_records": [
                {"attempt": 1, "rc": 1, "wall_s": 3600.0},
                {"attempt": 2, "rc": 0, "wall_s": 12.0},
            ], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exceeds accounted"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.01)
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, rk0, 0.01, budget_gpu_hours=0.1)
        # P1 (R7-9): Unsettled (actual_gpuh=None) duplicate final attempt & failed 3600s final attempt MUST reject 0.003333 GPUh!
        bs_u9 = self.host._state()
        bs_u9["by_request_key"][rk0] = {"topic": self.topic, "status": "done", "actual_gpuh": 0.003333}
        self.save(self.state_path, bs_u9)
        qfile.write_text(json.dumps({"version": 1, "next": 17, "tasks": [{
            "id": "T_UNSETTLED_DUP", "topic": self.topic, "argv_task": rk0, "status": "done",
            "reconcile_needed": False, "actual_gpuh": None, "attempts": 2, "rc": 0,
            "result_sha256": short_final_sha,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_short_final.json"],
            "attempt_records": [
                {"attempt": 2, "rc": 1, "wall_s": 3600.0},
                {"attempt": 2, "rc": 0, "wall_s": 12.0},
            ], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.003333)
        qfile.write_text(json.dumps({"version": 1, "next": 18, "tasks": [{
            "id": "T_UNSETTLED_FAIL_FINAL", "topic": self.topic, "argv_task": rk0, "status": "failed",
            "reconcile_needed": False, "actual_gpuh": None, "attempts": 1, "rc": 1,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_missing_u9.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 3600.0}], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.003333)
        # P1 (R7-8): Duplicate final attempt number (both labeled attempt=2: 3600s failed + 12s done) MUST bill 1.003333 GPUh!
        qfile.write_text(json.dumps({"version": 1, "next": 16, "tasks": [{
            "id": "T_DUP_FINAL_ATT", "topic": self.topic, "argv_task": rk0, "status": "done",
            "reconcile_needed": False, "actual_gpuh": 0.01, "attempts": 2, "rc": 0,
            "result_sha256": short_final_sha,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_short_final.json"],
            "attempt_records": [
                {"attempt": 2, "rc": 1, "wall_s": 3600.0},
                {"attempt": 2, "rc": 0, "wall_s": 12.0},
            ], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exceeds accounted"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.01)
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, rk0, 0.01, budget_gpu_hours=0.1)
        # P1-06 (R7-7): Unbound (no result_sha256) 12s file MUST NOT override 3600s attempt_records in verify_collected_gpu_cost!
        qfile.write_text(json.dumps({"version": 1, "next": 15, "tasks": [{
            "id": "T_P106_UNBOUND", "topic": self.topic, "argv_task": rk0, "status": "failed",
            "reconcile_needed": False, "actual_gpuh": 0.01, "attempts": 1, "rc": 1,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_short_final.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 3600.0}], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, rk0, 0.01, budget_gpu_hours=0.1)
        # P1-06: SHA-valid failed harvest WITHOUT wall_seconds MUST STILL enforce attempt_records wall_s floor!
        no_wall_p = self.repo / "experiments" / "p106_nowall.json"
        no_wall_p.parent.mkdir(parents=True, exist_ok=True)
        no_wall_raw = json.dumps({"status": "failed", "request": rk0}).encode("utf-8")
        no_wall_p.write_bytes(no_wall_raw)
        no_wall_sha = hashlib.sha256(no_wall_raw).hexdigest()
        qfile.write_text(json.dumps({"version": 1, "next": 12, "tasks": [{
            "id": "T_P106_SHA", "topic": self.topic, "argv_task": rk0, "status": "failed",
            "reconcile_needed": False, "actual_gpuh": 0.12, "harvest_reconciled": True, "attempts": 1, "rc": 1,
            "result_sha256": no_wall_sha,
            "argv": ["--task", rk0, "--local-json", "experiments/p106_nowall.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 3600.0}], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "failed reconciled harvest verification|exceeds accounted"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.12)
        # P1-06: Unverified bare harvest_reconciled=True flag without Bridge proof MUST NOT bypass historical wall_s floor!
        qfile.write_text(json.dumps({"version": 1, "next": 12, "tasks": [{
            "id": "T_P106", "topic": self.topic, "argv_task": rk0, "status": "failed",
            "reconcile_needed": False, "actual_gpuh": 0.12, "harvest_reconciled": True, "attempts": 1, "rc": 1,
            "argv": ["--task", rk0, "--local-json", "experiments/p106.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 3600.0}], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "failed reconciled harvest verification|exceeds accounted"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.12)
        # P1-07: Historical accounted_gpu_hours=0.12 MUST NOT absorb an unverified actual_gpuh=0.0 failed row with 3600s wall_s!
        qfile.write_text(json.dumps({"version": 1, "next": 12, "tasks": [{
            "id": "T_P107", "topic": self.topic, "argv_task": rk0, "status": "failed",
            "reconcile_needed": False, "actual_gpuh": 0.0, "attempts": 1, "rc": 1,
            "argv": ["--task", rk0, "--local-json", "experiments/p107.json"],
            "attempt_records": [{"attempt": 1, "rc": 1, "wall_s": 3600.0}], "history": [],
        }]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "actual_gpuh=0.0 without verified zero-cost proof"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, rk0, required=False, accounted_gpu_hours=0.12)
        # P2-01: verify_collected_gpu_cost MUST exclude registered non-standard foreign request keys!
        bs_p2 = self.host._state()
        bs_p2["by_request_key"]["custom-foreign-rk"] = {"topic": "NV99-01", "status": "done"}
        self.save(self.state_path, bs_p2)
        qfile.write_text(json.dumps({"version": 1, "next": 13, "tasks": [{
            "id": "T_P201", "topic": "NV99-01", "argv_task": "custom-foreign-rk", "note": f"replaces {rk1}",
            "status": "done", "reconcile_needed": False, "actual_gpuh": 2.5,
            "attempt_records": [{"attempt": 1, "rc": 0, "wall_s": 9000.0}],
        }]}), encoding="utf-8")
        self.assertEqual(self.ctrl.bridge.verify_collected_gpu_cost(self.topic, rk1, 0.0, budget_gpu_hours=0.1), 0.0)
        # P1-10: Multiple distinct packet_sha256 in request markdown MUST fail closed (never skip packet verification)!
        saved_req_md = req_path.read_bytes()
        try:
            req_path.write_bytes(saved_req_md + f"\npacket_sha256={'a' * 64}\n".encode("utf-8"))
            self.assertEqual(self.host._extract_expected_request_packet_sha(req_path)[0], "error")
        finally:
            req_path.write_bytes(saved_req_md)
        # SF-4 & P1-09: _book_archived_zero_gpu_cpu_seconds MUST ignore stale attempt, FAIL CLOSED on wrong digest/packet, and return byte-hash snapshot!
        stale_dir = req_path.parent / "attempts" / "a9_stale000"
        stale_dir.mkdir(parents=True, exist_ok=True)
        self.save(stale_dir / "reply.json", {
            "id": exec_id, "attempt_id": "a9_stale000", "evidence_digest": rec.get("evidence_digest"),
            "general": {"role": "execution", "cpu_seconds": 999.0},
        })
        self.save(attempt_dir / "reply.json", {
            "id": exec_id, "attempt_id": att_id, "evidence_digest": "wrong-digest",
            "general": {"role": "execution", "outcome": "infrastructure", "cpu_seconds": 888.0},
        })
        fake_next = {"spent": {"gpu_hours": 0.0, "cpu_seconds": 0.0}, "requests": {exec_id: rec}}
        fake_brec = {}
        fake_batch = {"items": {"arm1": {"request": exec_id, "status": "started", "attempt": att_id}}}
        with self.assertRaisesRegex(ValueError, "mismatched evidence_digest"):
            general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next, fake_brec, [exec_id], fake_batch)
        # P1-2: Dict-shaped reopened_batches.reconciled_actual_costs MUST extract booked GPUh (never return 0.0)!
        rk_booked_hist = f"{self.topic}-exec-0009"
        st_hist_dict = {
            "history": [],
            "reopened_batches": [{
                "reconciled_actual_costs": {
                    rk_booked_hist: {"actual_gpuh": 0.12, "cpu_seconds": 40.0, "task_ids": ["T_BH"], "harvest_status": "infrastructure"}
                }
            }],
        }
        self.assertAlmostEqual(general_local._accounted_gpuh_for_historical_request(st_hist_dict, rk_booked_hist), 0.12, places=6)
        # P2: Registered non-standard foreign request key in known_requests MUST NOT false-match via note!
        self.assertFalse(gb.queue_row_belongs_to(
            {"argv_task": "custom-foreign-rk", "note": f"supersedes {rk1}"},
            rk1,
            known_requests={"custom-foreign-rk"},
        ))
        # P1-6: _book_archived_zero_gpu_cpu_seconds MUST reject mismatched packet_sha256, non-zero gpuh, completed outcome, and conflicting attempt!
        self.save(attempt_dir / "reply.json", {
            "id": exec_id, "attempt_id": att_id, "evidence_digest": rec.get("evidence_digest"),
            "general": {"role": "execution", "outcome": "infrastructure", "cpu_seconds": 123.0, "packet_sha256": "0" * 64},
        })
        fake_next_pkt = {"spent": {"gpu_hours": 0.0, "cpu_seconds": 0.0}, "requests": {exec_id: rec}}
        with self.assertRaisesRegex(ValueError, "mismatched packet_sha256"):
            general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next_pkt, {}, [exec_id], fake_batch)
        self.save(attempt_dir / "reply.json", {
            "id": exec_id, "attempt_id": att_id, "evidence_digest": rec.get("evidence_digest"), "gpuh": 2.5,
            "general": {"role": "execution", "outcome": "completed", "cpu_seconds": 123.0, "packet_sha256": rec["packet"]["sha256"]},
        })
        with self.assertRaisesRegex(ValueError, "non-zero-archivable outcome"):
            general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next_pkt, {}, [exec_id], fake_batch)
        with self.assertRaisesRegex(ValueError, "conflicting slot attempt"):
            general_local._book_archived_zero_gpu_cpu_seconds(
                self.ctrl, fake_next_pkt, {}, [exec_id],
                {"items": {"arm1": {"request": exec_id, "status": "started", "attempt": "a9_other00"}}},
            )
        # P1-05c (R7-6): Reported zero-cost slot with missing Bridge record & 1.5 GPUh completed receipt MUST BE REJECTED!
        self.save(attempt_dir / "reply.json", {
            "id": exec_id, "attempt_id": att_id, "evidence_digest": rec.get("evidence_digest"), "gpuh": 1.5,
            "general": {"role": "execution", "outcome": "completed", "cpu_seconds": 10.0, "packet_sha256": rec["packet"]["sha256"]},
        })
        fake_rep_zero_batch = {"items": {"arm1": {
            "request": exec_id, "status": "reported", "outcome": "infrastructure",
            "cost": {"gpu_hours": 0, "cpu_seconds": 0}, "attempt": att_id,
        }}}
        with self.assertRaisesRegex(ValueError, "non-zero-archivable outcome"):
            general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next_pkt, {}, [exec_id], fake_rep_zero_batch)
        # Authentic current-attempt receipt books cleanly AND produces exact SHA-256 snapshot (P1-09)!
        self.save(attempt_dir / "reply.json", {
            "id": exec_id, "attempt_id": att_id, "evidence_digest": rec.get("evidence_digest"),
            "general": {"role": "execution", "outcome": "infrastructure", "cpu_seconds": 17.25, "packet_sha256": rec["packet"]["sha256"]},
        })
        snap_out = general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next, fake_brec, [exec_id], fake_batch)
        self.assertAlmostEqual(fake_next["spent"]["cpu_seconds"], 17.25, places=6)
        att_rel_k = (attempt_dir / "reply.json").relative_to(self.repo).as_posix()
        self.assertEqual(snap_out[exec_id][att_rel_k], hashlib.sha256((attempt_dir / "reply.json").read_bytes()).hexdigest())
        self.assertIn("__attempts_dir__", snap_out[exec_id])
        # P1-05: Requested slot (missing slot['attempt']) MUST STILL record __attempts_dir__ + Bridge attempt_id in snapshot!
        fake_req_batch = {"items": {"arm1": {"request": exec_id, "status": "requested"}}}
        fake_next_req = {"spent": {"gpu_hours": 0.0, "cpu_seconds": 0.0}, "requests": {exec_id: rec}}
        snap_req = general_local._book_archived_zero_gpu_cpu_seconds(self.ctrl, fake_next_req, {}, [exec_id], fake_req_batch)
        self.assertIn("__attempts_dir__", snap_req[exec_id])
        self.assertIn(att_rel_k, snap_req[exec_id])

    def test_pr143_partial_crash_storage_stop_custom_science_and_duration_parity(self):
        """PR #143 regressions covering T0227, T0228, T0232, T0237, T0239, T0233 + Codex R3 hardening."""
        import copy
        import os
        import general_bridge as gb
        import general_local

        # A. Dataset metadata scalar count exemption + P1-3 probes (incl. blank strings & hollow skeletons)
        self.assertFalse(self.host._has_nonempty_science_payload({
            "status": "infrastructure",
            "data": {"file": "x.npz", "sha256": "abc", "episodes": 1000, "windows": 986000},
            "inputs": {"path": "y.npz", "trajectories": 500},
        }))
        for must_block in (
            {"status": "infrastructure", "data": {"episodes": 1000}},
            {"status": "infrastructure", "data": {"file": None, "episodes": 40}},
            {"status": "infrastructure", "data": {"file": "   ", "episodes": 40}},  # R3 P1-3!
            {"status": "infrastructure", "data": {"file": [{}], "episodes": 40}},  # R3 P1-3!
            {"status": "infrastructure", "data": {"file": "x.npz", "episodes": [{"sr": 0.0}]}},
            {"status": "infrastructure", "data": {"file": "x.npz", "episodes": True}},
            {"status": "infrastructure", "data": {"file": "x.npz", "episodes": False}},
            {"status": "infrastructure", "data": {"file": "x.npz", "episodes": 10.5}},
            {"status": "infrastructure", "data": {"file": "x.npz", "episodes": -1}},
            {"status": "infrastructure", "data": {"file": "x.npz", "results": {"acc": 0.9}}},
            {"status": "infrastructure", "data": [1, 2, 3]},
            {"status": "infrastructure", "episodes": 100},
            {"status": "infrastructure", "episodes": False},
            {"status": "infrastructure", "wrapper": {"data": {"file": "x.npz", "episodes": 1000}}},
            {"status": "infrastructure", "storage": {"results": {"acc": 0.9}}},
        ):
            self.assertTrue(
                self.host._has_nonempty_science_payload(must_block),
                f"expected scientific payload detection for {must_block!r}",
            )

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)

        harvest_p = self.repo / claimed["workdir"] / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)

        def write_harvest(raw_bytes, *, task_overrides=None):
            harvest_p.write_bytes(raw_bytes)
            sha = hashlib.sha256(raw_bytes).hexdigest()
            trow = {
                "id": "T9227", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "result_sha256": sha, "actual_gpuh": None, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 10090.185, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }
            if task_overrides:
                trow.update(task_overrides)
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 2, "tasks": [trow]}), encoding="utf-8"
            )
            return sha

        # B. P0-1: Partial artifacts WITHOUT crash evidence MUST reject; WITH verified crash evidence (T0227) settles with contains_partial_artifacts=True
        write_harvest(json.dumps({
            "request": exec_id, "attempt": att_id, "status": "infrastructure",
            "data": {"file": "cube.npz", "episodes": 1000},
            "partial_trials": [{"final": 0.81, "curve": [0.3, 0.81]}],
            "wall_s": 10.0,
        }).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "partial scientific artifacts"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        write_harvest(json.dumps({
            "request": exec_id, "attempt": att_id, "status": "infrastructure", "stage": "fit",
            "child_rc": 1,
            "trace": "Traceback (most recent call last):\nRuntimeError: child failed",
            "child_error": {"trace": "Traceback (most recent call last):\nAssertionError"},
            "data": {"file": "cube.npz", "sha256": "abc", "episodes": 1000, "windows": 50000},
            "partial_trials": [{"seed": 1, "sr": 0}], "curve": [[100, 1.0]], "final": {"params": 10},
            "wall_s": 9214.546, "cpu_s": 9210.66,
        }).encode("utf-8"))
        dry_227 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        self.assertEqual(dry_227["proof"]["harvest_status"], "infrastructure")
        self.assertTrue(dry_227["proof"]["contains_partial_artifacts"])
        self.assertEqual(dry_227["proof"]["partial_artifact_keys"], ["curve", "final", "partial_trials"])
        self.assertAlmostEqual(dry_227["proof"]["billed_seconds"], 9214.546, places=3)
        self.assertAlmostEqual(dry_227["proof"]["cpu_seconds"], 9210.66, places=3)
        with self.assertRaisesRegex(ValueError, "supported scientific"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)

        # P0-3: Duplicate JSON keys in harvest JSON MUST reject
        dup_harvest = (
            '{"request":"' + exec_id + '","status":"infrastructure","results":[1],"results":[],'
            '"wall_s":3600,"wall_s":1}'
        ).encode("utf-8")
        write_harvest(dup_harvest)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # C. T0228 early storage_stop + P0-2 & R3 P0-2 nested storage/disk/suffix bypass probes
        write_harvest(json.dumps({
            "request": exec_id, "attempt": att_id, "stage": "storage_stop", "failed_at": "storage_preflight",
            "error": "insufficient persistent checkpoint capacity",
            "storage": {"selected": {".": {"path": "/tmp", "free": 100, "writable": True}}},
            "disk": [{"phase": "before", "free": 100, "needed": 500, "ok": False}],
            "runs": {}, "completed": {}, "forecasts": [], "formal_parity": {}, "versions": {},
            "wall_s": 0.022531, "cpu_s": 0.043436,
        }).encode("utf-8"), task_overrides={"attempt_records": [{"attempt": 1, "wall_s": 58.566, "rc": 0, "resumed": False}]})
        dry_228 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        self.assertEqual(dry_228["proof"]["harvest_status"], "infrastructure")
        self.assertEqual(dry_228["proof"]["tasks"][0]["harvest_status_source"], "early_stage_error")
        self.assertFalse(dry_228["proof"].get("contains_partial_artifacts", False))
        self.assertAlmostEqual(dry_228["proof"]["actual_gpuh"], 0.000006, places=6)
        with self.assertRaisesRegex(ValueError, "supported scientific"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        for bad_228 in (
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "storage": {"runs": [{"curve": [1, 2]}]}, "wall_s": 10.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "storage": {"eval_loss": [0.1, 0.4]}, "wall_s": 10.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "disk": [{"seed": 1, "sr": 0.8}], "wall_s": 10.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "disk": [{"phase": {"free": 100}}], "wall_s": 10.0},  # R3 P0-2 nested dict in disk!
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "environment": {"data": [1, 2]}, "wall_s": 10.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "environment": {"scientific_episodes": [1]}, "wall_s": 10.0},  # R3 P0-2!
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "environment": {"records": [{"x": 1}]}, "wall_s": 10.0},  # R3 P0-2!
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "environment": {"gates": {"g0": True}}, "wall_s": 10.0},  # R3 P0-2!
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "environment": {"probe_sr": 0.9}, "wall_s": 10.0},  # R3 P0-2 suffix!
            {"request": exec_id, "stage": "storage_stop", "error": "disk", "storage": {"custom": [{"x": 1}]}, "wall_s": 10.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk full", "runs": {"r1": {"steps": 10}}, "wall_s": 1.0},
            {"request": exec_id, "stage": "storage_stop", "error": "   ", "storage": {"free": 0}, "wall_s": 1.0},
            {"request": exec_id, "stage": "storage_stop", "error": "disk full", "completed": True, "wall_s": 1.0},
        ):
            write_harvest(json.dumps(bad_228).encode("utf-8"))
            with self.assertRaises(ValueError):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # D. Duration alias max + P1-4 CPU alias fail-closed + P0-4 settled prior walls + P0-5 unbound alias + P1-5 fallback
        write_harvest(json.dumps({
            "request": exec_id, "status": "infrastructure",
            "wall_seconds": 10.0, "wall_s": 3600.0, "elapsed": 5.0,
            "cpu_seconds": 12.0, "cpu_s": 400.0,
        }).encode("utf-8"))
        dry_max = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        self.assertAlmostEqual(dry_max["proof"]["billed_seconds"], 3600.0, places=3)
        self.assertAlmostEqual(dry_max["proof"]["cpu_seconds"], 400.0, places=3)
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.05, budget_gpu_hours=2.0)

        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=1.0)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=1.0)
        self.save(self.state_path, bstate)
        for bad_dur in (
            {"request": exec_id, "status": "infrastructure", "wall_seconds": 10.0, "wall_s": -1.0},
            {"request": exec_id, "status": "infrastructure", "elapsed": "bad"},
            {"request": exec_id, "status": "infrastructure", "wall_s": 10.0, "cpu_s": True},
        ):
            write_harvest(json.dumps(bad_dur).encode("utf-8"))
            with self.assertRaises(gb.ResourceCostMismatch):
                self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 1.0, budget_gpu_hours=2.0)
            with self.assertRaises(ValueError):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=1.0)

        # P0-4: Settled row (actual_gpuh=0.5) + 3600s non-resumed prior attempt + wall_s=1800 -> floor 1.5 GPUh!
        write_harvest(json.dumps({
            "request": exec_id, "status": "completed", "wall_s": 1800.0, "cpu_s": 100.0,
        }).encode("utf-8"), task_overrides={
            "actual_gpuh": 0.5, "attempts": 2,
            "attempt_records": [
                {"attempt": 1, "wall_s": 3600.0, "rc": 1, "resumed": False},
                {"attempt": 2, "wall_s": 1800.0, "rc": 0, "resumed": False},
            ],
            "history": [{"ev": "dispatch"}, {"ev": "exit", "rc": 1}, {"ev": "dispatch"}, {"ev": "exit", "rc": 0}],
        })
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=0.5)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=0.5)
        self.save(self.state_path, bstate)
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.5, budget_gpu_hours=2.0)
        with self.assertRaises(ValueError):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.5)

        # P0-5: Unbound failed row (result_sha256="") with 3600s attempt wall and unsigned local elapsed=1 -> MUST reject 0.001!
        write_harvest(json.dumps({"elapsed": 1.0}).encode("utf-8"), task_overrides={
            "status": "failed", "rc": 1, "result_sha256": "", "actual_gpuh": None,
            "attempt_records": [{"attempt": 1, "wall_s": 3600.0, "rc": 1, "resumed": False}],
        })
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.001, budget_gpu_hours=2.0)

        # P1-5: All wall aliases null/zero with single completed 3600s attempt -> BOTH controller checks reject 0.5!
        write_harvest(json.dumps({
            "request": exec_id, "status": "completed", "wall_seconds": 0.0, "wall_s": None, "elapsed": 0.0,
        }).encode("utf-8"), task_overrides={
            "status": "done", "rc": 0, "actual_gpuh": None, "attempts": 1,
            "attempt_records": [{"attempt": 1, "wall_s": 3600.0, "rc": 0, "resumed": False}],
        })
        with self.assertRaises(gb.ResourceCostMismatch):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.5, budget_gpu_hours=2.0)
        with self.assertRaises(ValueError):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.5)

        # R2 P0-4: Settled unsigned failed row (actual_gpuh=0.001 or 0.0, 3600s attempt, no SHA) -> BOTH controller checks reject!
        for low_settled in (0.001, 0.0):
            (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
                "version": 1, "next": 2, "tasks": [{
                    "id": "T9P04", "topic": self.topic, "status": "failed", "rc": 1, "node": "l40s-1",
                    "reconcile_needed": False, "argv_task": exec_id, "result_sha256": "",
                    "actual_gpuh": low_settled, "attempts": 1,
                    "argv": ["--task", exec_id, "--local-json", "experiments/nonexistent_p04.json"],
                    "attempt_records": [{"attempt": 1, "wall_s": 3600.0, "rc": 1, "resumed": False}],
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                }],
            }), encoding="utf-8")
            with self.assertRaises(gb.ResourceCostMismatch):
                self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.001, budget_gpu_hours=2.0)
            with self.assertRaises(ValueError):
                self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.001)

        # R2 P0-5: Signed failed row (result_sha256 non-empty) with MISSING local file MUST NOT fall back to no-artifact!
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", actual_gpuh=None)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", actual_gpuh=None)
        self.save(self.state_path, bstate)
        if harvest_p.exists():
            harvest_p.unlink()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9P05", "topic": self.topic, "status": "failed", "rc": 1, "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "result_sha256": "a" * 64, "actual_gpuh": None, "attempts": 1,
                "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "attempt_records": [{"attempt": 1, "wall_s": 60.0, "rc": 1, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "harvest file missing"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # P1-2, R2 P0-1, R3 P0-1 negative probes (incl. stop_gate1_failed & explicit null child_rc/exit_code!)
        for bad_sci in (
            {"status": "budget_stop", "completed": 0, "elapsed": 30.0},
            {"status": "budget_stop", "completed": "false", "elapsed": 30.0},
            {"status": "budget_stop", "error": 0, "elapsed": 30.0},
            {"status": "budget_stop", "nested": {"child_error": "boom"}, "elapsed": 30.0},
            {"status": "stop_gate1_failed", "results": {"sr": 0.5}, "wall_s": 60.0},  # R3 P0-1!
            {"status": "stop_gate_abort", "results": {"sr": 0.5}, "wall_s": 60.0},  # R3 P0-1!
            {"status": "completed", "child_rc": None, "results": {"sr": 0.5}, "wall_s": 60.0},  # R3 P0-1!
            {"status": "finished", "results": [{"exit_code": None}], "wall_s": 60.0},  # R3 P0-1!
            {"status": "training_failed", "child_rc": 1, "trace": "Traceback: Boom", "partial_trials": [{"sr": 0.5}], "wall_s": 3600.0},
            {"status": "completed", "child_rc": 1, "results": {"sr": 0.5}, "wall_s": 60.0},
            {"status": "completed", "trace": "Traceback: Boom", "results": {"sr": 0.5}, "wall_s": 60.0},
            {"status": "training_failed", "results": {"sr": 0.5}, "wall_s": 60.0},
            {"status": "P0_1_complete", "wall_seconds": 30.0},
            {"status": "P0_1_complete", "episodes": False, "wall_seconds": 30.0},
            {"status": "P0_1_complete", "results": [{}], "wall_seconds": 30.0},
            {"status": "cost_stop", "results": {"acc": 0.8}, "wall_seconds": 30.0},
            {"status": "error", "results": {"acc": 0.8}, "wall_seconds": 30.0},
            {"status": "infrastructure", "results": {"acc": 0.8}, "wall_seconds": 30.0},
        ):
            write_harvest(json.dumps(bad_sci).encode("utf-8"))
            with self.assertRaises(ValueError, msg=f"expected science reject for {bad_sci!r}"):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertFalse(gb.is_valid_science_harvest_status("stop_gate1_failed", has_science_payload=True))
        self.assertTrue(gb.is_valid_science_harvest_status("stop_gate0_headroom", has_science_payload=False))

        # T0232 dry-run check: status='budget_stop' + elapsed=30.604 + legal float .config.trace=0.95
        write_harvest(json.dumps({
            "status": "budget_stop", "elapsed": 30.604, "cpu_seconds": 30.028,
            "config": {"trace": 0.95},
            "runs": {"DR_101": {"curve": [{"steps": 8000, "episodes": [27.9, 28.1]}]}},
        }).encode("utf-8"), task_overrides={"attempt_records": [{"attempt": 1, "wall_s": 55.418, "rc": 0, "resumed": False}]})
        with self.assertRaisesRegex(ValueError, "scientific payload"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        dry_232 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertEqual(dry_232["proof"]["harvest_status"], "budget_stop")
        self.assertAlmostEqual(dry_232["proof"]["billed_seconds"], 30.604, places=3)

        # T0239 dry-run check: status='finished' + results[0..5].exit_code=0 -> science PASS, infra REJECT
        write_harvest(json.dumps({
            "status": "finished", "wall_seconds": 2683.031, "cpu_seconds": 2610.198,
            "results": [{"seed": i, "exit_code": 0, "sr": 0.7} for i in range(6)],
        }).encode("utf-8"), task_overrides={"attempt_records": [{"attempt": 1, "wall_s": 2720.0, "rc": 0, "resumed": False}]})
        with self.assertRaisesRegex(ValueError, "scientific payload"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        dry_239 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        self.assertEqual(dry_239["proof"]["harvest_status"], "finished")
        self.assertEqual(dry_239["proof"]["tasks"][0]["harvest_status_source"], "science_payload_status")
        self.assertAlmostEqual(dry_239["proof"]["billed_seconds"], 2683.031, places=3)

        # E. T0237 end-to-end: status='P0_1_complete' + non-empty science payload -> reconcile-harvest --science --apply
        #    -> idempotent replay -> R3 P0-3 tampered replay rejected -> G collect-harvest ALL SUCCEED!
        write_harvest(json.dumps({
            "status": "P0_1_complete", "wall_seconds": 180.0, "cpu_seconds": 25.0,
            "scientific_episodes": [{"sr": 1.0}], "P0_2": {"metrics": {"mse": 0.02}},
        }).encode("utf-8"), task_overrides={"attempt_records": [{"attempt": 1, "wall_s": 210.0, "rc": 0, "resumed": False}]})
        with self.assertRaisesRegex(ValueError, "scientific payload"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        settled_237 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertEqual(settled_237["proof"]["harvest_status"], "p0_1_complete")
        self.assertEqual(settled_237["proof"]["tasks"][0]["harvest_status_source"], "science_payload_status")
        self.assertAlmostEqual(settled_237["proof"]["actual_gpuh"], round(180.0 / 3600.0, 6), places=6)
        replay_237 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        self.assertEqual(replay_237["proof"]["harvest_status"], "p0_1_complete")

        # R2 P0-3 & R3 P0-3: Tampering settled proof (low GPU/CPU or non-zero rc in attempt_records) MUST fail replay AND collect-harvest!
        bs_forged = self.host._state()
        orig_rsh = copy.deepcopy(bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"])
        orig_ag = bs_forged["by_request_key"][exec_id]["actual_gpuh"]
        bs_forged["by_request_key"][exec_id]["actual_gpuh"] = 0.001
        bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"]["actual_gpuh"] = 0.001
        bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"]["cpu_seconds"] = 0.0
        bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"]["tasks"][0]["actual_gpuh"] = 0.001
        bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"]["tasks"][0]["cpu_seconds"] = 0.0
        self.save(self.state_path, bs_forged)
        qt_f = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))
        qt_f["tasks"][0]["actual_gpuh"] = 0.001
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(qt_f), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-bills"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        with self.assertRaises(ValueError):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, allow_verified_science_harvest=True)
        # Restore authentic proof, then test R3 P0-3 science replay rejecting rc=1 in attempt_records
        bs_forged["by_request_key"][exec_id]["actual_gpuh"] = orig_ag
        bs_forged["by_request_key"][exec_id]["reconciled_science_harvest"] = orig_rsh
        self.save(self.state_path, bs_forged)
        qt_f["tasks"][0]["actual_gpuh"] = orig_ag
        qt_f["tasks"][0]["attempt_records"][0]["rc"] = 1
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(qt_f), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rc == 0|rc==0"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=True)
        qt_f["tasks"][0]["attempt_records"][0]["rc"] = 0
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(qt_f), encoding="utf-8")

        area = self.ctrl.path(self.topic)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        mon_cid = "mon-cid-pr143"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            col_out = self.ctrl.collect_harvest(self.topic, exec_id)
        self.assertEqual(col_out["outcome"], "completed")
        self.assertEqual(col_out["science_harvest_collect"]["harvest_status"], "p0_1_complete")
        self.assertAlmostEqual(col_out["spent"]["gpu_hours"], round(180.0 / 3600.0, 6), places=6)

    def test_pr143_partial_crash_artifacts_block_ops_recover_and_r3_p1_1_cpu_floor(self):
        """P0-1 + R3 P1-1 + R3 P1-4 + R3 P0-3 + T0233 legacy done+BLOCKED+actual_gpuh=None end-to-end."""
        import copy
        import os
        import general_local
        import plan_strategy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        bstate["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)

        area = self.ctrl.path(self.topic)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )

        harvest_p = self.repo / claimed["workdir"] / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw_t227_low = json.dumps({
            "request": exec_id, "attempt": att_id, "status": "infrastructure", "stage": "fit",
            "child_rc": 1,
            "trace": "Traceback (most recent call last):\nRuntimeError: child failed",
            "child_error": {"trace": "Traceback (most recent call last):\nAssertionError"},
            "data": {"file": "cube.npz", "sha256": "abc", "episodes": 1000, "windows": 50000},
            "partial_trials": [{"seed": 1, "sr": 0}], "curve": [[100, 1.0]], "final": {"params": 10},
            "wall_s": 10.0, "cpu_s": 9.5,
        }).encode("utf-8")
        harvest_p.write_bytes(raw_t227_low)
        sha_low = hashlib.sha256(raw_t227_low).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9227L", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "argv": ["--task", exec_id, "--local-json", harvest_p.relative_to(self.repo).as_posix()],
                "result_sha256": sha_low, "actual_gpuh": None, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 15.0, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")

        settled = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertTrue(settled["proof"]["contains_partial_artifacts"])
        mon_cid = "mon-cid-pr143-pa"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # R3 P1-1: Tampering settled cpu_seconds down to 0.0 MUST fail BOTH _row_is_verified_reconciled_harvest AND reconcile!
        bs_cpu = self.host._state()
        orig_rh_cpu = copy.deepcopy(bs_cpu["by_request_key"][exec_id]["reconciled_harvest"])
        bs_cpu["by_request_key"][exec_id]["reconciled_harvest"]["cpu_seconds"] = 0.0
        bs_cpu["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0]["cpu_seconds"] = 0.0
        self.save(self.state_path, bs_cpu)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        bs_cpu["by_request_key"][exec_id]["reconciled_harvest"] = orig_rh_cpu
        self.save(self.state_path, bs_cpu)

        # R3 P0-3: Tampering infra replay harvest_status to 'failed' while file says 'infrastructure' MUST fail replay!
        bs_st = self.host._state()
        bs_st["by_request_key"][exec_id]["reconciled_harvest"]["harvest_status"] = "failed"
        bs_st["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0]["harvest_status"] = "failed"
        self.save(self.state_path, bs_st)
        with self.assertRaisesRegex(ValueError, "infra status mismatch"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        bs_st["by_request_key"][exec_id]["reconciled_harvest"] = orig_rh_cpu
        self.save(self.state_path, bs_st)

        with mock.patch.dict(os.environ, mon_env):
            rec_out = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
            self.assertEqual(rec_out["harvest_reconcile"]["harvest_status"], "infrastructure")
            # Even though 10s = 0.002778 GPUh << 0.15 cap, ops_recover MUST refuse auto-archival due to partial crash artifacts!
            with self.assertRaisesRegex(ValueError, "partial crash artifacts"):
                self.ctrl.ops_recover(self.topic, self.due, "attempting auto-archive of partial crash artifacts")

        # R3 P1-4: Partial-artifact flag on Bridge job record alone MUST still block ops_recover!
        bs_p14 = self.host._state()
        bs_p14["by_request_key"][exec_id]["reconciled_harvest"].pop("contains_partial_artifacts", None)
        bs_p14["by_request_key"][exec_id]["reconciled_harvest"].pop("partial_artifact_keys", None)
        bs_p14["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0].pop("contains_partial_artifacts", None)
        bs_p14["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0].pop("partial_artifact_keys", None)
        self.save(self.state_path, bs_p14)
        st_p14 = general_local.read_state(area)
        sl_p14 = next(iter(st_p14["batch"]["items"].values()))
        sl_p14["reconciled_harvest"].pop("contains_partial_artifacts", None)
        sl_p14["reconciled_harvest"].pop("partial_artifact_keys", None)
        sl_p14["reconciled_harvest"]["tasks"][0].pop("contains_partial_artifacts", None)
        sl_p14["reconciled_harvest"]["tasks"][0].pop("partial_artifact_keys", None)
        (area / "state.json").write_text(json.dumps(st_p14, indent=2), encoding="utf-8")
        # jobs[exec_mid]["reconciled_harvest"] still retains contains_partial_artifacts=True -> MUST still block!
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "partial crash artifacts"):
                self.ctrl.ops_recover(self.topic, self.due, "attempting bypass via cleared slot/rk flags")

    def test_pr143_legacy_done_blocked_null_gpuh_t0233_settlement(self):
        """T0233 legacy pre-PR#142 state (row/job done + BLOCKED + actual_gpuh=None + promoted reply.json gpuh=None
        + fileless failed queue row) settles honestly via reconcile-harvest while rejecting normal OK/completed done rows."""
        import copy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_fp = self.repo / rec["request"]
        parent_rp = req_fp.with_name("reply.json")
        att_rp = req_fp.parent / "attempts" / att_id / "reply.json"
        att_rp.parent.mkdir(parents=True, exist_ok=True)
        att_payload = {
            "id": exec_id, "verdict": "BLOCKED", "summary": "T0233 timeout", "gpuh": None,
            "general": {
                "role": "execution", "packet_sha256": rec["packet"]["sha256"],
                "outcome": "infrastructure", "cpu_seconds": None, "artifacts": [], "findings": [],
            },
        }
        parent_payload = dict(att_payload, kind=rec["kind"], attempt_id=att_id, evidence_digest=rec["evidence_digest"])
        att_rp.write_bytes(json.dumps(att_payload).encode("utf-8"))
        parent_raw = json.dumps(parent_payload).encode("utf-8")
        parent_rp.write_bytes(parent_raw)
        parent_sha = hashlib.sha256(parent_raw).hexdigest()

        bstate["jobs"][exec_mid].update(
            status="done", verdict="BLOCKED", rc=0, actual_gpuh=None, pid=None, worker_pid=None, reply_sha256=parent_sha
        )
        bstate["by_request_key"][exec_id].update(status="done", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)
        missing_json = (self.repo / claimed["workdir"] / "measurement.json").relative_to(self.repo).as_posix()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9233", "topic": self.topic, "status": "failed", "node": "boden-4090d",
                "reconcile_needed": False, "argv_task": exec_id, "rc": 2, "attempts": 2,
                "argv": ["--task", exec_id, "--local-json", missing_json],
                "actual_gpuh": None,
                "attempt_records": [
                    {"attempt": 1, "wall_s": 14453.244, "rc": 3, "resumed": True},
                    {"attempt": 2, "wall_s": 9.634, "rc": 2, "resumed": True},
                ],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")

        # Science mode MUST reject legacy done+BLOCKED+null_gpuh
        with self.assertRaisesRegex(ValueError, "not reconcile_needed"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        # Normal OK done row with actual_gpuh=None MUST still reject!
        bstate["jobs"][exec_mid]["verdict"] = "OK"
        bstate["by_request_key"][exec_id]["verdict"] = "OK"
        self.save(self.state_path, bstate)
        with self.assertRaisesRegex(ValueError, "not reconcile_needed"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        bstate["jobs"][exec_mid]["verdict"] = "BLOCKED"
        bstate["by_request_key"][exec_id]["verdict"] = "BLOCKED"
        self.save(self.state_path, bstate)

        # Completed outcome inside BLOCKED reply MUST reject legacy path!
        bad_parent = copy.deepcopy(parent_payload)
        bad_parent["general"]["outcome"] = "completed"
        bad_raw = json.dumps(bad_parent).encode("utf-8")
        parent_rp.write_bytes(bad_raw)
        att_rp.write_bytes(bad_raw)
        bstate["jobs"][exec_mid]["reply_sha256"] = hashlib.sha256(bad_raw).hexdigest()
        self.save(self.state_path, bstate)
        with self.assertRaisesRegex(ValueError, "null-cost override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # Restore genuine BLOCKED + infrastructure + gpuh=None -> apply + idempotent replay succeed cleanly!
        att_rp.write_bytes(json.dumps(att_payload).encode("utf-8"))
        parent_rp.write_bytes(parent_raw)
        bstate["jobs"][exec_mid]["reply_sha256"] = parent_sha
        self.save(self.state_path, bstate)
        res_233 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertTrue(res_233["proof"]["legacy_done_null_cost"])
        self.assertTrue(res_233["proof"]["null_cost_reply_override"])
        self.assertAlmostEqual(res_233["proof"]["actual_gpuh"], round(14462.878 / 3600.0, 6), places=6)
        self.assertAlmostEqual(res_233["proof"]["cpu_seconds"], 14462.878, places=3)
        rep_233 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        self.assertTrue(rep_233["idempotent_queue_sync"])
        # P2-1: dry-run on already-settled request MUST share replay semantics cleanly!
        dry_rep_233 = self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        self.assertTrue(dry_rep_233["idempotent_queue_sync"])
        self.assertFalse(dry_rep_233["applied"])
        self.ctrl.bridge.ensure_gpu_available(
            self.topic, exec_id, required=True, allow_verified_reconciled_harvest=True
        )

        # P2-2: Exercise complete controller booking + budget overrun hold on T0233 (~4.017466 GPUh > 0.75 budget),
        # AND separately verify reopen_handoff accounting (matching production NV501-14 scientific review state).
        import os
        import general_local
        import plan_strategy
        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-t0233"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        st_before_rec = copy.deepcopy(general_local.read_state(area))

        # Path 1: G reconcile --harvest-reconciled books full 4.017466 GPUh & 14462.878 CPU s and triggers overrun hold!
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: legacy T0233 timeout", review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            rec_233 = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        self.assertTrue(rec_233["harvest_reconcile"]["budget_overrun"])
        self.assertAlmostEqual(rec_233["harvest_reconcile"]["actual_gpuh"], round(14462.878 / 3600.0, 6), places=6)
        self.assertTrue(plan_strategy.stopped(area, self.topic))
        st_after_rec = general_local.read_state(area)
        self.assertAlmostEqual(st_after_rec["spent"]["gpu_hours"], round(14462.878 / 3600.0, 6), places=6)
        self.assertAlmostEqual(st_after_rec["spent"]["cpu_seconds"], 14462.878, places=3)

        # Path 2: Restore pre-reconcile state and verify reopen_handoff books the exact same 4.017466 GPUh (zero loss)
        (plan_strategy.hold_dir(area, self.topic) / "stop.json").unlink(missing_ok=True)
        (area / "codex_result.json").unlink(missing_ok=True)
        (area / "state.json").write_text(json.dumps(st_before_rec, indent=2), encoding="utf-8")
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            "resource budgets require finite nonnegative gpu_hours and cpu_seconds",
            review_kind=general_local.REVIEW_KIND_SCIENTIFIC,
        )
        rec_dir = self.queue / "general_recoveries" / self.topic
        rec_dir.mkdir(parents=True, exist_ok=True)
        res_sha = hashlib.sha256((area / "codex_result.json").read_bytes()).hexdigest()
        approval_obj = {
            "status": "APPROVED", "issued_by": "idea-manager", "topic": self.topic,
            "request": exec_id, "role": "execution", "generation": st_before_rec["generation"],
            "request_sha256": rec["request_sha256"], "result_sha256": res_sha,
            "direction_session": st_before_rec["pack"]["direction_session"],
            "source": "manager-t0233-reopen", "unavailable": "boden-4090d timeout",
        }
        app_path = rec_dir / f"{exec_id}.json"
        app_raw = json.dumps(approval_obj).encode("utf-8")
        app_path.write_bytes(app_raw)
        app_ptr = {"path": f"general_recoveries/{self.topic}/{exec_id}.json", "sha256": hashlib.sha256(app_raw).hexdigest()}
        dir_env = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": st_before_rec["pack"]["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": st_before_rec["pack"]["direction_session"],
        }
        with mock.patch.dict(os.environ, dir_env):
            reopen_out = self.ctrl.reopen_handoff(self.topic, self.research, self.due, app_ptr)
        self.assertEqual(reopen_out["reopen_index"], 1)
        st_after_reopen = general_local.read_state(area)
        self.assertAlmostEqual(st_after_reopen["spent"]["gpu_hours"], round(14462.878 / 3600.0, 6), places=6)
        self.assertAlmostEqual(st_after_reopen["spent"]["cpu_seconds"], 14462.878, places=3)

    def test_pr143_r5_r7_compatibility_legacy_alias_upgrade_and_custom_status_lifecycles(self):
        """PR #143 R5 regressions closing Codex R4 P1-1 + P2-1/2/3/4:
        - P1-1: Legacy R7 settled proof (wall_seconds=60, cpu_s=120 -> R7 booked 0.016667 GPUh / 60s CPU fallback)
          rejects default replay with actionable --upgrade-legacy-aliases hint, blocks tampered <R7 proofs even
          with --upgrade-legacy-aliases, upgrades monotonically with delta audit via --upgrade-legacy-aliases
          (both dry-run and apply + two-store crash recovery), and syncs ONLY the +60s CPU delta into controller
          spent via sync_harvest_upgrade (triggering budget_overrun hold when crossing 80s CPU budget);
        - P2-4: Full apply -> replay -> collect_harvest lifecycle for BOTH budget_stop and finished."""
        import copy
        import os
        import general_local
        import plan_strategy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-r5"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        harvest_p = self.repo / claimed["workdir"] / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        raw_r7 = json.dumps({
            "request": exec_id, "attempt": att_id, "status": "infrastructure",
            "wall_seconds": 60.0, "cpu_s": 120.0,
        }).encode("utf-8")
        harvest_p.write_bytes(raw_r7)
        sha_r7 = hashlib.sha256(raw_r7).hexdigest()
        rel_h = harvest_p.relative_to(self.repo).as_posix()
        r7_gpuh = round(60.0 / 3600.0, 6)
        r7_proof = {
            "schema_version": 1, "mode": "infrastructure", "request": exec_id,
            "task_ids": ["T9181"], "harvest_sha256": sha_r7,
            "harvest_sha256_by_task": {"T9181": sha_r7},
            "harvest_status": "infrastructure", "billed_seconds": 60.0,
            "cpu_seconds": 60.0, "cpu_seconds_source": "wall_clock_fallback",
            "actual_gpuh": r7_gpuh,
            "tasks": [{
                "task_id": "T9181", "node": "l40s-1", "remote_job_id": None,
                "harvest_path": rel_h, "harvest_sha256": sha_r7,
                "harvest_status": "infrastructure", "harvest_status_source": "status",
                "wall_seconds": 60.0, "remote_duration_sec": None,
                "billed_seconds": 60.0, "cpu_seconds": 60.0,
                "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": r7_gpuh,
            }],
            "at": "2026-12-26T00:00:00Z",
        }
        # Simulate P2-3 crash between Bridge write and gpu_tasks.json write (queue still actual_gpuh=None)
        bstate["jobs"][exec_mid].update(
            status="done", verdict="BLOCKED", rc=-10, actual_gpuh=r7_gpuh, pid=None, worker_pid=None,
            reconciled_harvest=copy.deepcopy(r7_proof),
        )
        bstate["by_request_key"][exec_id].update(
            status="done", verdict="BLOCKED", actual_gpuh=r7_gpuh, reconciled_harvest=copy.deepcopy(r7_proof),
        )
        self.save(self.state_path, bstate)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9181", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "argv": ["--task", exec_id, "--local-json", rel_h],
                "result_sha256": sha_r7, "actual_gpuh": None, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 65.0, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")

        # 1) Default replay (dry-run & apply) MUST reject under-billed cpu_s=120 with actionable hint!
        with self.assertRaisesRegex(ValueError, "upgrade-legacy-aliases"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        with self.assertRaisesRegex(ValueError, "upgrade-legacy-aliases"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)

        # 2) Tampered proof below R7 floor (cpu=10 < 60) MUST be rejected EVEN WITH upgrade_legacy_aliases=True!
        bs_tamp = self.host._state()
        bs_tamp["by_request_key"][exec_id]["reconciled_harvest"]["cpu_seconds"] = 10.0
        bs_tamp["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0]["cpu_seconds"] = 10.0
        self.save(self.state_path, bs_tamp)
        with self.assertRaisesRegex(ValueError, "under-bills"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False, upgrade_legacy_aliases=True)
        self.save(self.state_path, bstate)

        # 3) Explicit dry-run & apply --upgrade-legacy-aliases monotonically books +60s CPU delta & recovers queue!
        up_dry = self.host.reconcile_harvest_actual_cost(
            exec_id, self.repo, apply=False, science=False, upgrade_legacy_aliases=True, note="r7-migration"
        )
        self.assertFalse(up_dry["applied"])
        self.assertTrue(up_dry["upgraded_legacy_aliases"])
        self.assertAlmostEqual(up_dry["delta_gpuh"], 0.0, places=6)
        self.assertAlmostEqual(up_dry["delta_cpu_seconds"], 60.0, places=3)
        self.assertAlmostEqual(up_dry["proof"]["cpu_seconds"], 120.0, places=3)

        up_app = self.host.reconcile_harvest_actual_cost(
            exec_id, self.repo, apply=True, science=False, upgrade_legacy_aliases=True, note="r7-migration"
        )
        self.assertTrue(up_app["applied"])
        self.assertTrue(up_app["upgraded_legacy_aliases"])
        self.assertAlmostEqual(up_app["delta_cpu_seconds"], 60.0, places=3)
        self.assertAlmostEqual(up_app["proof"]["cpu_seconds"], 120.0, places=3)
        # Subsequent ordinary dry-run and apply replay BOTH pass cleanly without flag!
        self.assertFalse(self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)["upgraded_legacy_aliases"])
        self.assertTrue(self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)["idempotent_queue_sync"])

        # 4) Simulate controller state that had ALREADY booked the R7 60s CPU before upgrading -> sync_harvest_upgrade
        #    books ONLY the +60s delta (total 120s, NOT 180s) and triggers budget_overrun (>80s CPU cap)!
        st_pre_up = general_local.read_state(area)
        st_pre_up["spent"] = {"gpu_hours": r7_gpuh, "cpu_seconds": 60.0}
        st_pre_up["reconciled_harvest_rks"] = [exec_id]
        st_pre_up["reconciled_harvest_tids"] = ["T9181"]
        st_pre_up["requests"][exec_id]["harvest_reconcile"] = {
            "actual_gpuh": r7_gpuh, "cpu_seconds": 60.0, "task_ids": ["T9181"],
            "harvest_status": "infrastructure", "harvest_sha256": sha_r7, "budget_overrun": False, "at": "2026-12-26T00:00:00Z",
        }
        sl_pre = next(iter(st_pre_up["batch"]["items"].values()))
        sl_pre.update(
            status="not_run", outcome="infrastructure",
            cost={"gpu_hours": r7_gpuh, "cpu_seconds": 60.0},
            reason="Host harvest-reconciled actual-cost settlement (infrastructure, tasks=T9181)",
            harvest_reconciled=True, reconciled_harvest=copy.deepcopy(r7_proof),
        )
        (area / "state.json").write_text(json.dumps(st_pre_up, indent=2), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            sync_out = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertFalse(sync_out["idempotent"])
            self.assertAlmostEqual(sync_out["delta_gpuh"], 0.0, places=6)
            self.assertAlmostEqual(sync_out["delta_cpu_seconds"], 60.0, places=3)
            self.assertAlmostEqual(sync_out["spent"]["cpu_seconds"], 120.0, places=3)
            self.assertTrue(sync_out["budget_overrun"])
            self.assertTrue(plan_strategy.stopped(area, self.topic))
            # Idempotent second call adds 0!
            sync_out2 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertTrue(sync_out2["idempotent"])
            self.assertAlmostEqual(sync_out2["spent"]["cpu_seconds"], 120.0, places=3)

    def _run_science_custom_status_lifecycle(self, status_lbl, payload_obj, exp_stat):
        import os
        import general_local

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()
        e_mid = self.spawned[-1]
        bs_c = self.host._state()
        e_id = bs_c["jobs"][e_mid]["contract"]["id"]
        a_id = bs_c["jobs"][e_mid]["attempt_id"]
        cl_c = self.ctrl.start(self.topic, e_id, a_id)
        bs_c["jobs"][e_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bs_c["by_request_key"][e_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bs_c)
        hp_c = self.repo / cl_c["workdir"] / f"{status_lbl}.json"
        hp_c.parent.mkdir(parents=True, exist_ok=True)
        raw_c = json.dumps(payload_obj).encode("utf-8")
        hp_c.write_bytes(raw_c)
        sha_c = hashlib.sha256(raw_c).hexdigest()
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": f"T95_{status_lbl}", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": e_id,
                "argv": ["--task", e_id, "--local-json", hp_c.relative_to(self.repo).as_posix()],
                "result_sha256": sha_c, "actual_gpuh": None, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 130.0, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": e_id, "attempt": a_id},
            }],
        }), encoding="utf-8")
        s_out = self.host.reconcile_harvest_actual_cost(e_id, self.repo, apply=True, science=True)
        self.assertEqual(s_out["proof"]["harvest_status"], exp_stat)
        r_out = self.host.reconcile_harvest_actual_cost(e_id, self.repo, apply=True, science=True)
        self.assertTrue(r_out["idempotent_queue_sync"])
        dry_r = self.host.reconcile_harvest_actual_cost(e_id, self.repo, apply=False, science=True)
        self.assertTrue(dry_r["idempotent_queue_sync"])
        area_c = self.ctrl.path(self.topic)
        general_local.publish_result(
            self.ctrl, area_c, general_local.read_state(area_c), "review",
            f"{e_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        mon_cid = f"mon-cid-{status_lbl}"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        with mock.patch.dict(os.environ, mon_env):
            col_c = self.ctrl.collect_harvest(self.topic, e_id)
        self.assertEqual(col_c["outcome"], "completed")
        self.assertEqual(col_c["science_harvest_collect"]["harvest_status"], exp_stat)

    def test_pr143_r5_budget_stop_full_lifecycle(self):
        """P2-4: Full apply -> replay -> dry-run replay -> collect_harvest lifecycle for budget_stop (T0232)."""
        self._run_science_custom_status_lifecycle(
            "budget_stop",
            {"status": "budget_stop", "elapsed": 30.604, "cpu_seconds": 30.028,
             "config": {"trace": 0.95}, "runs": {"DR_101": {"curve": [{"steps": 8000, "episodes": [27.9]}]}}},
            "budget_stop",
        )

    def test_pr143_r5_finished_full_lifecycle(self):
        """P2-4: Full apply -> replay -> dry-run replay -> collect_harvest lifecycle for finished (T0239)."""
        self._run_science_custom_status_lifecycle(
            "finished",
            {"status": "finished", "wall_seconds": 120.0, "cpu_seconds": 45.0,
             "results": [{"seed": i, "exit_code": 0, "sr": 0.72} for i in range(6)]},
            "finished",
        )

    def test_pr142_r8_r3_m1_m2_m3_symmetry_and_zero_cost_note_only(self):
        """PR #142 R8 regressions covering remote R3-M1..M3."""
        import os
        import general_local

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.75, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        req_path = self.repo / rec["request"]
        att_dir = req_path.parent / "attempts" / att_id
        att_dir.mkdir(parents=True, exist_ok=True)
        mon_cid = "mon-cid-r8"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        (att_dir / "reply.json").write_text(
            '{"id":"' + exec_id + '","verdict":"OK","gpuh":2.0,"gpuh":0.0}',
            encoding="utf-8",
        )
        self.assertIsNone(self.host._valid_attempt_reply(att_dir, rec["contract"], att_id))
        (att_dir / "reply.json").unlink()
        self.assertIsNone(self.host._extract_json_from_text('{"id":"x","gpuh":1,"gpuh":0}'))

        bad_flag_legacy_row = {
            "id": "T_LEGACY_BAD", "topic": self.topic, "argv_task": "", "note": f"retrying {exec_id}",
            "status": "cancelled", "reconcile_needed": False, "attempts": 0,
            "actual_gpuh": 0.0, "est_gpuh": 0.0, "vram_mib": 0, "runner_pid": None,
            "argv": ["--task", exec_id, "--local-json", "experiments/r8_legacy_bad.json"],
            "attempt_records": [], "history": [],
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [bad_flag_legacy_row]}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])

        unrel_row = {
            "id": "T_UNREL", "topic": self.topic, "argv_task": "", "note": "unrelated note",
            "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
            "argv": ["--local-json", "experiments/r8_unrel.json"],
            "attempt_records": [],
            "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(unrel_row, exec_id))
        bad_flag_note_row = {
            "id": "T_BADFLAG", "topic": self.topic, "argv_task": "", "note": f"retrying {exec_id}",
            "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
            "argv": ["--task", exec_id, "--local-json", "experiments/r8_badflag.json"],
            "attempt_records": [],
            "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(bad_flag_note_row, exec_id))
        good_note_only_row = {
            "id": "T_NOTEONLY", "topic": self.topic, "argv_task": "", "note": f"handoff {exec_id}",
            "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
            "argv": ["--local-json", "experiments/r8_noteonly.json"],
            "attempt_records": [],
            "history": [{"ev": "cancel", "confirmed_stopped": True}],
        }
        self.assertTrue(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(good_note_only_row, exec_id))

        bstate["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [good_note_only_row]}), encoding="utf-8"
        )
        self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [bad_flag_note_row]}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True, require_known_rks=[exec_id])
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [good_note_only_row]}), encoding="utf-8"
        )
        area = self.ctrl.path(self.topic)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            rec_r3m3 = self.ctrl.ops_recover(self.topic, self.due, "R3-M3 pure note-only zero-cost cancel", zero_side_effect_verified=True)
        self.assertTrue(rec_r3m3["ops_recovery"])
        self.assertEqual(rec_r3m3["mode"], "replan")

        rk0 = f"{self.topic}-general-execution-0001-0000000001"
        rk1 = f"{self.topic}-general-execution-0002-0000000002"
        st_m2 = general_local.read_state(area)
        st_m2["pending_plan"] = None
        st_m2["pending_acceptance"] = None
        st_m2["batch"] = None
        st_m2["requests"][rk0] = {"id": rk0, "role": "execution", "topic": self.topic}
        st_m2["requests"][rk1] = {"id": rk1, "role": "execution", "topic": self.topic}
        acc_p_m2 = area / "r8_m2_acc.json"
        self.save(acc_p_m2, {"opportunities": {"op1": {"state": "open", "reason": "retry"}}})
        acc_ptr_m2 = {"path": acc_p_m2.relative_to(self.repo).as_posix(), "sha256": hashlib.sha256(acc_p_m2.read_bytes()).hexdigest()}
        st_m2["history"] = [
            {
                "event": "hist-0", "acceptance": acc_ptr_m2,
                "items": {"arm0": {"request": rk0, "status": "reported", "outcome": "infrastructure",
                                   "cost": {"gpu_hours": 0.10, "cpu_seconds": 100},
                                   "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 100}}}},
                "continuation": {"decision": "continue"},
            },
            {
                "event": "hist-1", "acceptance": acc_ptr_m2,
                "items": {"arm1": {"request": rk1, "status": "reported", "outcome": "infrastructure",
                                   "cost": {"gpu_hours": 0.0, "cpu_seconds": 10},
                                   "contract": {"budget": {"gpu_hours": 0.5, "cpu_seconds": 100}}}},
                "continuation": {"decision": "continue"},
            },
        ]
        (area / "state.json").write_text(json.dumps(st_m2, indent=2), encoding="utf-8")
        bstate_m2 = self.host._state()
        bstate_m2["by_request_key"][rk0] = {"topic": self.topic, "status": "done", "actual_gpuh": 0.10, "primary_mail": f"local-{rk0}"}
        bstate_m2["by_request_key"][rk1] = {"topic": self.topic, "status": "done", "actual_gpuh": 0.0, "primary_mail": f"local-{rk1}"}
        bstate_m2["jobs"][f"local-{rk0}"] = {"status": "done", "actual_gpuh": 0.10}
        bstate_m2["jobs"][f"local-{rk1}"] = {"status": "done", "actual_gpuh": 0.0}
        self.save(self.state_path, bstate_m2)

        ambig_tasks = [{"id": "T_AMB", "topic": self.topic, "argv_task": "custom_slug",
                        "note": f"replaces {rk0} with {rk1}", "status": "running", "reconcile_needed": True}]
        self.assertEqual(
            general_local._disputed_queue_task_ids(self.ctrl, self.topic, [rk1], tasks_snapshot=ambig_tasks, known_requests={rk0, rk1}),
            ["T_AMB@CONFLICT"],
        )

        active_4 = [
            {"id": "T1", "topic": self.topic, "argv_task": f"{self.topic}-probe", "note": f"run {rk1}",
             "status": "running", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
             "argv": ["--task", f"{self.topic}-probe", "--local-json", "experiments/r8_t1.json"],
             "attempt_records": [], "history": []},
            {"id": "T2", "topic": self.topic, "argv_task": "stage0a_probe", "note": f"hist {rk0}",
             "status": "running", "reconcile_needed": True, "attempts": 1, "actual_gpuh": 0.04,
             "argv": ["--task", "stage0a_probe", "--local-json", "experiments/r8_t2.json"],
             "attempt_records": [{"attempt": 1, "wall_s": 144.0, "rc": 0}], "history": []},
            {"id": "T3", "topic": self.topic, "argv_task": "", "note": f"hist paid {rk0}",
             "status": "running", "reconcile_needed": True, "attempts": 1, "actual_gpuh": 0.06,
             "argv": ["--local-json", "experiments/r8_t3.json"],
             "attempt_records": [{"attempt": 1, "wall_s": 216.0, "rc": 0}], "history": []},
            {"id": "T4", "topic": self.topic, "argv_task": "manual_probe", "note": "ad-hoc diagnostic",
             "status": "running", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
             "argv": ["--task", "manual_probe", "--local-json", "experiments/r8_t4.json"],
             "attempt_records": [], "history": []},
        ]
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 5, "tasks": active_4}), encoding="utf-8"
        )
        with self.assertRaises(general_local.ResourceCostMismatch) as ctx_m2:
            general_local.can_retry_engineering(self.ctrl, st_m2)
        reason_m2 = str(ctx_m2.exception)
        self.assertIn(f"T1@{rk1},T2@{rk0},T3@{rk0},T4@TOPIC", reason_m2)

        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            reason_m2, review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        settled_4 = [
            {"id": "T1", "topic": self.topic, "argv_task": f"{self.topic}-probe", "note": f"run {rk1}",
             "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
             "argv": ["--task", f"{self.topic}-probe", "--local-json", "experiments/r8_t1.json"],
             "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
            {"id": "T2", "topic": self.topic, "argv_task": "stage0a_probe", "note": f"hist {rk0}",
             "status": "done", "reconcile_needed": False, "attempts": 1, "actual_gpuh": 0.04,
             "argv": ["--task", "stage0a_probe", "--local-json", "experiments/r8_t2.json"],
             "attempt_records": [{"attempt": 1, "wall_s": 144.0, "rc": 0}], "history": []},
            {"id": "T3", "topic": self.topic, "argv_task": "", "note": f"hist paid {rk0}",
             "status": "done", "reconcile_needed": False, "attempts": 1, "actual_gpuh": 0.06,
             "argv": ["--local-json", "experiments/r8_t3.json"],
             "attempt_records": [{"attempt": 1, "wall_s": 216.0, "rc": 0}], "history": []},
            {"id": "T4", "topic": self.topic, "argv_task": "manual_probe", "note": "ad-hoc diagnostic",
             "status": "cancelled", "reconcile_needed": False, "attempts": 0, "actual_gpuh": 0.0,
             "argv": ["--task", "manual_probe", "--local-json", "experiments/r8_t4.json"],
             "attempt_records": [], "history": [{"ev": "cancel", "confirmed_stopped": True}]},
        ]
        import copy as _copy_r8
        for bad_idx in (1, 2, 3):
            tampered_4 = _copy_r8.deepcopy(settled_4)
            tampered_4[bad_idx]["argv"] = ["--task", rk1, "--local-json", f"experiments/r8_tamp_{bad_idx}.json"]
            (self.state_path.parent / "gpu_tasks.json").write_text(
                json.dumps({"version": 1, "next": 5, "tasks": tampered_4}), encoding="utf-8"
            )
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "unbound, rebound"):
                    self.ctrl.ops_recover(self.topic, self.due, f"P1-1 tampered argv idx={bad_idx}")

        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 5, "tasks": settled_4}), encoding="utf-8"
        )
        with mock.patch.dict(os.environ, mon_env):
            rec_r3m2 = self.ctrl.ops_recover(self.topic, self.due, "R3-M2 4-shape disputed recovery")
        self.assertTrue(rec_r3m2["ops_recovery"])
        self.assertEqual(rec_r3m2["mode"], "replan_after_queue_reconcile")

    def test_pr143_r6_codex_r5_p1_1_to_p1_5_closure(self):
        """PR #143 R6 regressions closing Codex R5 P1-1..P1-5 + P2 audit-chain integrity:
        - P1-1: wall_seconds=60, cpu_s=10 settled under R7 as wall_clock_fallback=60s -> tampered to 15s MUST fail
          ordinary replay, upgrade replay, AND controller bridge verification;
        - P1-2: R7 harvest booked directly via reopen_handoff (reopened_batches[].reconciled_actual_costs) upgrades cleanly
          via sync_harvest_upgrade booking ONLY the delta;
        - P1-3: Historical accepted batch upgrade updates history[].items[].cost, triggers item-budget hold when crossing
          item budget (even if topic budget suffices), and passes ensure_gpu_available(accounted_gpu_hours=...);
        - P1-4: scientific_episodes / records / gates inside status='infrastructure' harvest are strictly blocked;
        - P1-5: Tampering T0233 promoted reply.json AFTER Bridge settlement MUST fail host replay (dry-run & apply);
        - P2: Tampering legacy_alias_upgrades delta arithmetic or synced prefix MUST fail sync_harvest_upgrade."""
        import copy
        import os
        import general_local
        import plan_strategy

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.05, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        rec = self.ctrl.status(self.topic)["requests"][exec_id]
        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-r6"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        harvest_p = self.repo / claimed["workdir"] / "measurement.json"
        harvest_p.parent.mkdir(parents=True, exist_ok=True)
        rel_h = harvest_p.relative_to(self.repo).as_posix()

        # P1-4: scientific_episodes / records / gates inside status='infrastructure' MUST all be rejected!
        bstate["jobs"][exec_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bstate["by_request_key"][exec_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bstate)
        for sci_key, sci_val in (
            ("scientific_episodes", [{"seed": 1, "sr": 0.81}]),
            ("records", [{"seed": 1, "loss": 0.2}]),
            ("gates", {"gate0": True}),
        ):
            raw_p14 = json.dumps({
                "request": exec_id, "status": "infrastructure", "stage": "storage_stop",
                "error": "disk", sci_key: sci_val, "wall_s": 10.0,
            }).encode("utf-8")
            harvest_p.write_bytes(raw_p14)
            sha_p14 = hashlib.sha256(raw_p14).hexdigest()
            (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
                "version": 1, "next": 2, "tasks": [{
                    "id": "T9P14", "topic": self.topic, "status": "done", "node": "l40s-1",
                    "reconcile_needed": False, "argv_task": exec_id,
                    "argv": ["--task", exec_id, "--local-json", rel_h],
                    "result_sha256": sha_p14, "actual_gpuh": None, "attempts": 1, "rc": 0,
                    "attempt_records": [{"attempt": 1, "wall_s": 12.0, "rc": 0, "resumed": False}],
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                }],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scientific payload"):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)

        # P1-1: R7 proof (wall_seconds=60, cpu_s=10 -> R7 fallback cpu=60) tampered to cpu=15 MUST fail ALL paths!
        raw_p11 = json.dumps({"request": exec_id, "status": "infrastructure", "wall_seconds": 60.0, "cpu_s": 10.0}).encode("utf-8")
        harvest_p.write_bytes(raw_p11)
        sha_p11 = hashlib.sha256(raw_p11).hexdigest()
        gpuh_60 = round(60.0 / 3600.0, 6)
        tampered_p11_proof = {
            "schema_version": 1, "mode": "infrastructure", "request": exec_id,
            "task_ids": ["T9P11"], "harvest_sha256": sha_p11, "harvest_sha256_by_task": {"T9P11": sha_p11},
            "harvest_status": "infrastructure", "billed_seconds": 60.0,
            "cpu_seconds": 15.0, "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": gpuh_60,
            "tasks": [{
                "task_id": "T9P11", "node": "l40s-1", "remote_job_id": None,
                "harvest_path": rel_h, "harvest_sha256": sha_p11, "harvest_status": "infrastructure",
                "harvest_status_source": "status", "wall_seconds": 60.0, "remote_duration_sec": None,
                "billed_seconds": 60.0, "cpu_seconds": 15.0, "cpu_seconds_source": "wall_clock_fallback",
                "actual_gpuh": gpuh_60,
            }],
            "at": "2026-12-26T00:00:00Z",
        }
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=gpuh_60, reconciled_harvest=copy.deepcopy(tampered_p11_proof))
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=gpuh_60, reconciled_harvest=copy.deepcopy(tampered_p11_proof))
        self.save(self.state_path, bstate)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9P11", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "argv": ["--task", exec_id, "--local-json", rel_h],
                "result_sha256": sha_p11, "actual_gpuh": gpuh_60, "harvest_reconciled": True, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 65.0, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-bills"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        with self.assertRaisesRegex(ValueError, "under-bills"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False, upgrade_legacy_aliases=True)
        with self.assertRaises(ValueError):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, allow_verified_reconciled_harvest=True)

        # P1-2 & P1-3 & P2-Audit: R7 proof (wall_seconds=60, wall_s=600, cpu_s=600) booked via reopened_batches AND
        # in historical accepted history[] (item budget 0.05 GPUh, topic budget sufficient):
        raw_p13 = json.dumps({"request": exec_id, "status": "infrastructure", "wall_seconds": 60.0, "wall_s": 600.0, "cpu_s": 600.0}).encode("utf-8")
        harvest_p.write_bytes(raw_p13)
        sha_p13 = hashlib.sha256(raw_p13).hexdigest()
        r7_p13 = copy.deepcopy(tampered_p11_proof)
        r7_p13.update(harvest_sha256=sha_p13, harvest_sha256_by_task={"T9P11": sha_p13}, cpu_seconds=60.0)
        r7_p13["tasks"][0].update(harvest_sha256=sha_p13, cpu_seconds=60.0)
        bstate["jobs"][exec_mid].update(status="done", actual_gpuh=gpuh_60, reconciled_harvest=copy.deepcopy(r7_p13))
        bstate["by_request_key"][exec_id].update(status="done", actual_gpuh=gpuh_60, reconciled_harvest=copy.deepcopy(r7_p13))
        self.save(self.state_path, bstate)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2, "tasks": [{
                "id": "T9P11", "topic": self.topic, "status": "done", "node": "l40s-1",
                "reconcile_needed": False, "argv_task": exec_id,
                "argv": ["--task", exec_id, "--local-json", rel_h],
                "result_sha256": sha_p13, "actual_gpuh": gpuh_60, "harvest_reconciled": True, "attempts": 1, "rc": 0,
                "attempt_records": [{"attempt": 1, "wall_s": 65.0, "rc": 0, "resumed": False}],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }), encoding="utf-8")
        # Upgrade host proof monotonically from 0.016667/60s -> 0.166667/600s
        up_p13 = self.host.reconcile_harvest_actual_cost(
            exec_id, self.repo, apply=True, science=False, upgrade_legacy_aliases=True, note="p13-upgrade"
        )
        self.assertAlmostEqual(up_p13["delta_gpuh"], round(540.0 / 3600.0, 6), places=6)
        self.assertAlmostEqual(up_p13["delta_cpu_seconds"], 540.0, places=3)

        # P1-2: Controller booked directly via reopen_handoff (reopened_batches[].reconciled_actual_costs, NO rec['harvest_reconcile'])
        st_p12 = general_local.read_state(area)
        orig_batch_snap = copy.deepcopy(st_p12["batch"])
        st_p12["batch"] = None
        st_p12["spent"] = {"gpu_hours": gpuh_60, "cpu_seconds": 60.0}
        st_p12["reconciled_harvest_rks"] = [exec_id]
        st_p12["reconciled_harvest_tids"] = ["T9P11"]
        st_p12["reopened_batches"] = [{
            "reopen_index": 1, "after_history_len": 0, "batch": copy.deepcopy(orig_batch_snap),
            "reconciled_actual_costs": {
                exec_id: {"actual_gpuh": gpuh_60, "cpu_seconds": 60.0, "task_ids": ["T9P11"], "harvest_status": "infrastructure"}
            },
        }]
        (area / "state.json").write_text(json.dumps(st_p12, indent=2), encoding="utf-8")
        # P2-Audit: tampering delta_gpuh in legacy_alias_upgrades MUST fail sync_harvest_upgrade!
        bs_bad_d = self.host._state()
        orig_up_entry = copy.deepcopy(bs_bad_d["by_request_key"][exec_id]["reconciled_harvest"]["legacy_alias_upgrades"])
        bs_bad_d["by_request_key"][exec_id]["reconciled_harvest"]["legacy_alias_upgrades"][0]["delta_gpuh"] = 0.0
        bs_bad_d["jobs"][exec_mid]["reconciled_harvest"]["legacy_alias_upgrades"][0]["delta_gpuh"] = 0.0
        self.save(self.state_path, bs_bad_d)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "invalid or non-monotonic bounds/deltas"):
                self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
        bs_bad_d["by_request_key"][exec_id]["reconciled_harvest"]["legacy_alias_upgrades"] = orig_up_entry
        bs_bad_d["jobs"][exec_mid]["reconciled_harvest"]["legacy_alias_upgrades"] = copy.deepcopy(orig_up_entry)
        self.save(self.state_path, bs_bad_d)

        with mock.patch.dict(os.environ, mon_env):
            s12 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
        self.assertAlmostEqual(s12["delta_gpuh"], 0.15, places=6)
        self.assertAlmostEqual(s12["delta_cpu_seconds"], 540.0, places=3)
        self.assertTrue(s12["budget_overrun"])
        self.assertTrue(plan_strategy.stopped(area, self.topic))
        st_p12_after = general_local.read_state(area)
        self.assertAlmostEqual(st_p12_after["spent"]["gpu_hours"], round(600.0 / 3600.0, 6), places=6)
        self.assertAlmostEqual(st_p12_after["reopened_batches"][0]["reconciled_actual_costs"][exec_id]["actual_gpuh"], round(600.0 / 3600.0, 6), places=6)

        # P1-3: Historical accepted batch (history[] slot with item budget 0.05 GPUh, ample topic budget)
        (plan_strategy.hold_dir(area, self.topic) / "stop.json").unlink(missing_ok=True)
        st_p13 = copy.deepcopy(st_p12)
        st_p13["reopened_batches"] = []
        hist_slot = copy.deepcopy(next(iter(orig_batch_snap["items"].values())))
        hist_slot.update(status="not_run", outcome="infrastructure", cost={"gpu_hours": gpuh_60, "cpu_seconds": 60.0},
                         harvest_reconciled=True, reconciled_harvest=copy.deepcopy(r7_p13))
        st_p13["history"] = [
            {"event": "h0", "items": {"reconcile": hist_slot}, "continuation": {"decision": "continue"}},
            {"event": "h1", "items": {}, "continuation": {"decision": "continue"}},
        ]
        st_p13["requests"][exec_id]["harvest_reconcile"] = {
            "actual_gpuh": gpuh_60, "cpu_seconds": 60.0, "task_ids": ["T9P11"],
            "harvest_status": "infrastructure", "harvest_sha256": sha_p13, "budget_overrun": False, "at": "2026-12-26T00:00:00Z",
        }
        (area / "state.json").write_text(json.dumps(st_p13, indent=2), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            s13 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
        self.assertTrue(s13["budget_overrun"])
        self.assertTrue(plan_strategy.stopped(area, self.topic))
        st_p13_after = general_local.read_state(area)
        hist_acc = general_local._accounted_gpuh_for_historical_request(st_p13_after, exec_id)
        self.assertAlmostEqual(hist_acc, round(600.0 / 3600.0, 6), places=6)
        self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=False, accounted_gpu_hours=hist_acc)

        # P1-5: Tampering T0233 promoted reply.json AFTER Bridge settlement MUST fail host replay (dry-run & apply)!
        req_fp = self.repo / rec["request"]
        parent_rp = req_fp.with_name("reply.json")
        att_rp = req_fp.parent / "attempts" / att_id / "reply.json"
        att_rp.parent.mkdir(parents=True, exist_ok=True)
        att_p15 = {
            "id": exec_id, "verdict": "BLOCKED", "summary": "T0233 timeout", "gpuh": None,
            "general": {"role": "execution", "packet_sha256": rec["packet"]["sha256"],
                        "outcome": "infrastructure", "cpu_seconds": None, "artifacts": [], "findings": []},
        }
        par_p15 = dict(att_p15, kind=rec["kind"], attempt_id=att_id, evidence_digest=rec["evidence_digest"])
        att_rp.write_bytes(json.dumps(att_p15).encode("utf-8"))
        par_raw = json.dumps(par_p15).encode("utf-8")
        parent_rp.write_bytes(par_raw)
        par_sha = hashlib.sha256(par_raw).hexdigest()
        if harvest_p.exists():
            harvest_p.unlink()
        bs_p15 = self.host._state()
        bs_p15["jobs"][exec_mid].update(
            status="done", verdict="BLOCKED", rc=0, actual_gpuh=None, pid=None, worker_pid=None, reply_sha256=par_sha,
        )
        bs_p15["jobs"][exec_mid].pop("reconciled_harvest", None)
        bs_p15["by_request_key"][exec_id].update(status="done", verdict="BLOCKED", actual_gpuh=None)
        bs_p15["by_request_key"][exec_id].pop("reconciled_harvest", None)
        self.save(self.state_path, bs_p15)
        pre_q_p15 = {
            "version": 1, "next": 2, "tasks": [{
                "id": "T9P15", "topic": self.topic, "status": "failed", "node": "boden-4090d",
                "reconcile_needed": False, "argv_task": exec_id, "rc": 2, "attempts": 2,
                "argv": ["--task", exec_id, "--local-json", rel_h], "actual_gpuh": None,
                "attempt_records": [
                    {"attempt": 1, "wall_s": 14453.244, "rc": 3, "resumed": True},
                    {"attempt": 2, "wall_s": 9.634, "rc": 2, "resumed": True},
                ],
                "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
            }],
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(pre_q_p15), encoding="utf-8")
        self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)
        # Simulate crash before queue write + tamper promoted reply.json to verdict=OK, gpuh=7!
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(pre_q_p15), encoding="utf-8")
        parent_rp.write_bytes(json.dumps(dict(par_p15, verdict="OK", gpuh=7.0)).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "reply_sha256 mismatch"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=False)
        with self.assertRaisesRegex(ValueError, "reply_sha256 mismatch"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=True, science=False)

    def test_pr143_r7_p1_1_to_p1_3_and_p2_closure(self):
        """R7 closure: strict cpu_seconds_source & multi-task CPU sum, P1-2 archive guard, P1-3 multi-round snapshot, P2-1..P2-4."""
        import copy
        import os
        import general_local

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        att_id = job["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-r7"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        wd_rel = claimed["workdir"]
        rel_h1 = f"{wd_rel}/r7_t1.json"
        rel_h2 = f"{wd_rel}/r7_t2.json"
        h1_p = self.repo / rel_h1
        h2_p = self.repo / rel_h2
        h1_p.parent.mkdir(parents=True, exist_ok=True)
        # Task 1: wall_s=30, cpu_s=2 -> triggers P2-1 check (wall_clock_fallback stays wall_clock_fallback!)
        raw_h1 = json.dumps({
            "status": "budget_stop", "request": exec_id, "attempt": att_id,
            "wall_s": 30.0, "cpu_s": 2.0, "metrics": {"score": 0.91},
        }).encode("utf-8")
        # Task 2: elapsed=12, cpu_seconds=20 -> reported CPU
        raw_h2 = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "elapsed": 12.0, "cpu_seconds": 20.0, "metrics": {"score": 0.92},
        }).encode("utf-8")
        h1_p.write_bytes(raw_h1)
        h2_p.write_bytes(raw_h2)
        sha1 = hashlib.sha256(raw_h1).hexdigest()
        sha2 = hashlib.sha256(raw_h2).hexdigest()

        # Pre-PR#143 R7 proof for two tasks: T1 saw only attempt_records=6s (fallback), T2 saw 12s/20s (reported)
        gpuh_6 = round(6.0 / 3600.0, 6)
        gpuh_12 = round(12.0 / 3600.0, 6)
        r7_proof = {
            "request": exec_id, "mode": "science", "harvest_status": "completed",
            "task_ids": ["T7A", "T7B"], "harvest_sha256": "",
            "harvest_sha256_by_task": {"T7A": sha1, "T7B": sha2},
            "billed_seconds": 18.0, "cpu_seconds": 26.0, "cpu_seconds_source": "mixed",
            "actual_gpuh": round(gpuh_6 + gpuh_12, 6),
            "null_cost_reply_override": False, "legacy_done_null_cost": False,
            "verified_attempt_reply_sha256": None, "ignored_truncated_attempt_reply_sha256": None,
            "tasks": [
                {
                    "task_id": "T7A", "harvest_path": rel_h1, "harvest_sha256": sha1,
                    "harvest_status": "budget_stop", "billed_seconds": 6.0,
                    "cpu_seconds": 6.0, "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": gpuh_6,
                },
                {
                    "task_id": "T7B", "harvest_path": rel_h2, "harvest_sha256": sha2,
                    "harvest_status": "completed", "billed_seconds": 12.0,
                    "cpu_seconds": 20.0, "cpu_seconds_source": "reported", "actual_gpuh": gpuh_12,
                },
            ],
        }
        q_init = {
            "version": 1, "next": 3, "tasks": [
                {
                    "id": "T7A", "topic": self.topic, "status": "done", "node": "4090-a",
                    "reconcile_needed": False, "argv_task": exec_id, "rc": 0, "attempts": 1,
                    "argv": ["--task", exec_id, "--local-json", rel_h1],
                    "actual_gpuh": gpuh_6, "result_sha256": sha1,
                    "science_harvest_reconciled": True,
                    "attempt_records": [{"attempt": 1, "wall_s": 6.0, "rc": 0}],
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                },
                {
                    "id": "T7B", "topic": self.topic, "status": "done", "node": "4090-a",
                    "reconcile_needed": False, "argv_task": exec_id, "rc": 0, "attempts": 1,
                    "argv": ["--task", exec_id, "--local-json", rel_h2],
                    "actual_gpuh": gpuh_12, "result_sha256": sha2,
                    "science_harvest_reconciled": True,
                    "attempt_records": [{"attempt": 1, "wall_s": 12.0, "rc": 0}],
                    "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
                },
            ],
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_init), encoding="utf-8")
        bs = self.host._state()
        bs["jobs"][exec_mid].update(
            status="done", verdict="OK", rc=0, actual_gpuh=r7_proof["actual_gpuh"],
            pid=None, worker_pid=None, reconciled_science_harvest=copy.deepcopy(r7_proof),
        )
        bs["by_request_key"][exec_id].update(
            status="done", verdict="OK", actual_gpuh=r7_proof["actual_gpuh"],
            reconciled_science_harvest=copy.deepcopy(r7_proof),
        )
        self.save(self.state_path, bs)

        # P2-1: Upgrade T7A (wall_s=30, cpu_s=2) MUST raise T7A cpu to 30s AND KEEP cpu_seconds_source='wall_clock_fallback'!
        up = self.host.reconcile_harvest_actual_cost(
            exec_id, self.repo, apply=True, science=True, upgrade_legacy_aliases=True, note="r7-upgrade"
        )
        self.assertAlmostEqual(up["proof"]["cpu_seconds"], 50.0, places=3)
        self.assertAlmostEqual(up["delta_cpu_seconds"], 24.0, places=3)
        bs_up = self.host._state()
        up_proof = bs_up["by_request_key"][exec_id]["reconciled_science_harvest"]
        self.assertEqual(up_proof["tasks"][0]["cpu_seconds_source"], "wall_clock_fallback")
        self.assertAlmostEqual(up_proof["tasks"][0]["cpu_seconds"], 30.0, places=3)

        # P1-1a/b/c: Deleting or tampering cpu_seconds_source to '' or 'bogus' MUST fail host replay & general_bridge!
        for bad_src in ("", "bogus", None):
            bs_bad = copy.deepcopy(bs_up)
            bs_bad["by_request_key"][exec_id]["reconciled_science_harvest"]["tasks"][0]["cpu_seconds_source"] = bad_src
            bs_bad["by_request_key"][exec_id]["reconciled_science_harvest"]["tasks"][0]["cpu_seconds"] = 2.0
            self.save(self.state_path, bs_bad)
            with self.assertRaisesRegex(ValueError, "cpu_seconds_source"):
                self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
            q_now = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))
            self.assertFalse(self.ctrl.bridge._row_is_verified_science_harvest(q_now["tasks"][0], exec_id))

        # Publish closed engineering review so collect_harvest & sync_harvest_upgrade can run end-to-end
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )

        # P1-1b: Multi-task aggregate cpu_seconds < sum(tp["cpu_seconds"]) MUST fail host replay & collect_harvest (both Bridge guard & controller sum check)!
        bs_sum = copy.deepcopy(bs_up)
        bs_sum["by_request_key"][exec_id]["reconciled_science_harvest"]["cpu_seconds"] = 35.0  # < 30 + 20
        bs_sum["jobs"][exec_mid]["reconciled_science_harvest"]["cpu_seconds"] = 35.0
        self.save(self.state_path, bs_sum)
        with self.assertRaisesRegex(ValueError, "aggregate cpu_seconds.*task sum"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "under-bills task sum|original GPU queue already records this request"):
                self.ctrl.collect_harvest(self.topic, exec_id)

        # P1-1d: rsh["actual_gpuh"] != rk["actual_gpuh"] MUST fail collect_harvest!
        bs_ag = copy.deepcopy(bs_up)
        bs_ag["by_request_key"][exec_id]["reconciled_science_harvest"]["actual_gpuh"] = 0.0001
        self.save(self.state_path, bs_ag)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "mismatches Bridge record"):
                self.ctrl.collect_harvest(self.topic, exec_id)

        # P2-3a: Claiming null_cost_reply_override=True without any reply.json MUST fail host replay!
        bs_nc = copy.deepcopy(bs_up)
        bs_nc["by_request_key"][exec_id]["reconciled_science_harvest"]["null_cost_reply_override"] = True
        self.save(self.state_path, bs_nc)
        with self.assertRaisesRegex(ValueError, "null_cost_reply_override=True without valid reply.json override"):
            self.host.reconcile_harvest_actual_cost(exec_id, self.repo, apply=False, science=True)

        # Restore valid upgraded proof and collect_harvest cleanly
        self.save(self.state_path, bs_up)
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.collect_harvest(self.topic, exec_id)

        # P2-3b & P2-4: sync_harvest_upgrade rejects dual proof, job mismatch, negative/zero-delta, bad task_id
        bs_s = copy.deepcopy(bs_up)
        bs_s["by_request_key"][exec_id]["reconciled_harvest"] = {"fake": True}
        self.save(self.state_path, bs_s)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "conflicting reconciled_science_harvest and reconciled_harvest"):
                self.ctrl.sync_harvest_upgrade(self.topic, exec_id)

        bs_j = copy.deepcopy(bs_up)
        bs_j["jobs"][exec_mid]["actual_gpuh"] = 9.999
        self.save(self.state_path, bs_j)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "invalid upgraded cost metadata"):
                self.ctrl.sync_harvest_upgrade(self.topic, exec_id)

        bs_zd = copy.deepcopy(bs_up)
        u0 = copy.deepcopy(bs_zd["by_request_key"][exec_id]["reconciled_science_harvest"]["legacy_alias_upgrades"][0])
        u_zero = {
            "previous_actual_gpuh": u0["new_actual_gpuh"], "previous_cpu_seconds": u0["new_cpu_seconds"],
            "new_actual_gpuh": u0["new_actual_gpuh"], "new_cpu_seconds": u0["new_cpu_seconds"],
            "delta_gpuh": 0.0, "delta_cpu_seconds": 0.0, "tasks_delta": [], "note": "noop", "at": "2026-12-26T00:00:00Z",
        }
        bs_zd["by_request_key"][exec_id]["reconciled_science_harvest"]["legacy_alias_upgrades"].append(u_zero)
        bs_zd["jobs"][exec_mid]["reconciled_science_harvest"] = copy.deepcopy(
            bs_zd["by_request_key"][exec_id]["reconciled_science_harvest"]
        )
        self.save(self.state_path, bs_zd)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "invalid or non-monotonic bounds/deltas"):
                self.ctrl.sync_harvest_upgrade(self.topic, exec_id)

        bs_btid = copy.deepcopy(bs_up)
        u_btid = {
            "previous_actual_gpuh": u0["new_actual_gpuh"], "previous_cpu_seconds": u0["new_cpu_seconds"],
            "new_actual_gpuh": round(u0["new_actual_gpuh"] + 0.001, 6), "new_cpu_seconds": u0["new_cpu_seconds"],
            "delta_gpuh": 0.001, "delta_cpu_seconds": 0.0,
            "tasks_delta": [{
                "task_id": "T_UNKNOWN", "previous_actual_gpuh": 0.0, "new_actual_gpuh": 0.001, "delta_gpuh": 0.001,
                "previous_cpu_seconds": 0.0, "new_cpu_seconds": 0.0, "delta_cpu_seconds": 0.0,
            }],
            "note": "bad-tid", "at": "2026-12-26T00:00:01Z",
        }
        bs_btid["by_request_key"][exec_id]["reconciled_science_harvest"]["legacy_alias_upgrades"].append(u_btid)
        bs_btid["by_request_key"][exec_id]["reconciled_science_harvest"]["actual_gpuh"] = u_btid["new_actual_gpuh"]
        bs_btid["by_request_key"][exec_id]["actual_gpuh"] = u_btid["new_actual_gpuh"]
        bs_btid["jobs"][exec_mid]["actual_gpuh"] = u_btid["new_actual_gpuh"]
        bs_btid["jobs"][exec_mid]["reconciled_science_harvest"] = copy.deepcopy(
            bs_btid["by_request_key"][exec_id]["reconciled_science_harvest"]
        )
        self.save(self.state_path, bs_btid)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "invalid tasks_delta arithmetic"):
                self.ctrl.sync_harvest_upgrade(self.topic, exec_id)

        # P1-2: Controller already booked exec_id at OLD cost, Bridge upgraded to NEW cost -> _assert_booked_harvest_matches blocks archive!
        st_cur = general_local.read_state(area)
        with self.assertRaisesRegex(ValueError, "run G sync-harvest-upgrade first"):
            general_local._assert_booked_harvest_matches(st_cur, exec_id, up_proof["actual_gpuh"] + 0.1, 50.0)
        general_local._assert_booked_harvest_matches(st_cur, exec_id, up_proof["actual_gpuh"], 50.0)

        # P1-3 (end-to-end): Multi-round in-place retained science slot upgraded via sync_harvest_upgrade STILL passes ops_recover!
        # Round 1 ops_recover (science_harvest_accept) records original handoff in local_reopens -> prior_in_place_handoffs.
        self.save(self.state_path, bs_up)
        with mock.patch.dict(os.environ, mon_env):
            rec_r1 = self.ctrl.ops_recover(self.topic, self.due, "R7 P1-3 round-1 science_harvest_accept")
        self.assertEqual(rec_r1["mode"], "science_harvest_accept")
        # Round 2 spawns read-only accept for the retained batch, then stalls as reconcile_needed -> closed engineering review.
        self.host.tick(spawn=self.spawn)
        acc_mid = self.spawned[-1]
        bs_acc = self.host._state()
        acc_id = bs_acc["jobs"][acc_mid]["contract"]["id"]
        bs_acc["jobs"][acc_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs_acc["by_request_key"][acc_id].update(status="reconcile_needed", verdict="BLOCKED")
        self.save(self.state_path, bs_acc)
        st_r2 = general_local.read_state(area)
        general_local.publish_result(
            self.ctrl, area, st_r2, "review",
            f"{acc_id}: Round-2 read-only accept transient error",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        # Now append a second monotonic alias upgrade on Bridge and run G sync-harvest-upgrade in-place
        # (so cur_slot != res_slot AND s_rec["local_handoff"] is in prior_in_place_handoffs, NOT old_handoff_sha!).
        raw_h2_v2 = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "elapsed": 12.0, "wall_s": 48.0, "cpu_seconds": 20.0, "metrics": {"score": 0.92},
        }).encode("utf-8")
        h2_p.write_bytes(raw_h2_v2)
        sha2_v2 = hashlib.sha256(raw_h2_v2).hexdigest()
        bs_u2 = self.host._state()
        p_u2 = copy.deepcopy(bs_u2["by_request_key"][exec_id]["reconciled_science_harvest"])
        old_g2 = p_u2["actual_gpuh"]
        old_c2 = p_u2["cpu_seconds"]
        gpuh_48 = round(48.0 / 3600.0, 6)
        new_g2 = round(p_u2["tasks"][0]["actual_gpuh"] + gpuh_48, 6)
        new_c2 = round(p_u2["tasks"][0]["cpu_seconds"] + 20.0, 6)
        p_u2["harvest_sha256_by_task"]["T7B"] = sha2_v2
        p_u2["tasks"][1]["harvest_sha256"] = sha2_v2
        p_u2["tasks"][1]["actual_gpuh"] = gpuh_48
        p_u2["tasks"][1]["billed_seconds"] = 48.0
        p_u2["actual_gpuh"] = new_g2
        p_u2["cpu_seconds"] = new_c2
        p_u2["legacy_alias_upgrades"].append({
            "previous_actual_gpuh": old_g2, "previous_cpu_seconds": old_c2,
            "new_actual_gpuh": new_g2, "new_cpu_seconds": new_c2,
            "delta_gpuh": round(new_g2 - old_g2, 6), "delta_cpu_seconds": 0.0,
            "tasks_delta": [{
                "task_id": "T7B", "previous_actual_gpuh": gpuh_12, "new_actual_gpuh": gpuh_48,
                "delta_gpuh": round(gpuh_48 - gpuh_12, 6),
                "previous_cpu_seconds": 20.0, "new_cpu_seconds": 20.0, "delta_cpu_seconds": 0.0,
            }],
            "note": "r7-p13-round2", "at": "2026-12-26T00:01:00Z",
        })
        bs_u2["by_request_key"][exec_id].update(actual_gpuh=new_g2, reconciled_science_harvest=copy.deepcopy(p_u2))
        bs_u2["jobs"][exec_mid].update(actual_gpuh=new_g2, reconciled_science_harvest=copy.deepcopy(p_u2))
        self.save(self.state_path, bs_u2)
        q_u2 = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))
        q_u2["tasks"][1]["result_sha256"] = sha2_v2
        q_u2["tasks"][1]["actual_gpuh"] = gpuh_48
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_u2), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            rec_r2 = self.ctrl.ops_recover(self.topic, self.due, "R7 P1-3 round-2 ops_recover after upgrade")
        self.assertEqual(rec_r2["mode"], "accept_only")

        # P2-2: Fileless failed row with emptied attempt_records (min_billed_s == 0) MUST be rejected by _row_is_verified_reconciled_harvest!
        bs_f = copy.deepcopy(bs_up)
        rel_miss = f"{wd_rel}/missing_fail.json"
        fl_proof = {
            "request": exec_id, "mode": "infrastructure", "harvest_status": "infrastructure",
            "task_ids": ["T7F"], "harvest_sha256": "", "harvest_sha256_by_task": {"T7F": ""},
            "billed_seconds": 6.0, "cpu_seconds": 6.0, "cpu_seconds_source": "wall_clock_fallback",
            "actual_gpuh": gpuh_6,
            "tasks": [{
                "task_id": "T7F", "harvest_path": rel_miss, "harvest_sha256": "",
                "harvest_status": "infrastructure", "billed_seconds": 6.0,
                "cpu_seconds": 6.0, "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": gpuh_6,
            }],
        }
        bs_f["by_request_key"][exec_id].update(
            actual_gpuh=gpuh_6, reconciled_harvest=fl_proof, reconciled_science_harvest=None,
        )
        bs_f["jobs"][exec_mid].update(actual_gpuh=gpuh_6, reconciled_harvest=fl_proof, reconciled_science_harvest=None)
        self.save(self.state_path, bs_f)
        q_fl = {
            "id": "T7F", "topic": self.topic, "status": "failed", "node": "4090-a",
            "reconcile_needed": False, "harvest_reconciled": True, "argv_task": exec_id,
            "rc": 2, "attempts": 1, "argv": ["--task", exec_id, "--local-json", rel_miss],
            "actual_gpuh": gpuh_6, "attempt_records": [],
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
        }
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_fl, exec_id))
        q_fl["attempt_records"] = [{"attempt": 1, "wall_s": 6.0, "rc": 2}]
        self.assertTrue(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_fl, exec_id))

        # R7-P1-1: Host-legitimate 0-aggregate-delta + positive task-level delta upgrade (reply.json padded aggregate CPU)
        # MUST sync cleanly (refreshing slot[proof_key] & meta['legacy_alias_upgrades']), then return idempotent=True on replay!
        raw_h2_v3 = json.dumps({
            "status": "completed", "request": exec_id, "attempt": att_id,
            "elapsed": 12.0, "wall_s": 48.0, "cpu_s": 60.0, "metrics": {"score": 0.92},
        }).encode("utf-8")
        h2_p.write_bytes(raw_h2_v3)
        sha2_v3 = hashlib.sha256(raw_h2_v3).hexdigest()
        # Simulate aggregate proof cpu_seconds already padded to 500.0 by reply.json while T7B task cpu rises 20 -> 60 (+40s)
        bs_pad = copy.deepcopy(bs_u2)
        p_pad_old = copy.deepcopy(p_u2)
        p_pad_old["cpu_seconds"] = 500.0
        p_pad_old["legacy_alias_upgrades"][-1]["new_cpu_seconds"] = 500.0
        p_pad_old["legacy_alias_upgrades"][-1]["delta_cpu_seconds"] = round(
            500.0 - p_pad_old["legacy_alias_upgrades"][-1]["previous_cpu_seconds"], 6
        )
        # Set controller state to reflect old padded proof at 500.0 CPU before task-level upgrade
        st_pad = general_local.read_state(area)
        st_pad["requests"][exec_id]["science_harvest_collect"]["cpu_seconds"] = 500.0
        st_pad["requests"][exec_id]["science_harvest_collect"]["legacy_alias_upgrades"] = copy.deepcopy(
            p_pad_old["legacy_alias_upgrades"]
        )
        for s_pad in st_pad["batch"]["items"].values():
            if s_pad.get("request") == exec_id:
                s_pad["cost"]["cpu_seconds"] = 500.0
                s_pad["reconciled_science_harvest"] = copy.deepcopy(p_pad_old)
        (area / "state.json").write_text(json.dumps(st_pad, indent=2), encoding="utf-8")
        # Now build upgraded Bridge proof with delta_gpuh=0.0, delta_cpu_seconds=0.0, tasks_delta=[T7B +40s]
        p_pad_new = copy.deepcopy(p_pad_old)
        p_pad_new["harvest_sha256_by_task"]["T7B"] = sha2_v3
        p_pad_new["tasks"][1]["harvest_sha256"] = sha2_v3
        p_pad_new["tasks"][1]["cpu_seconds"] = 60.0
        p_pad_new["tasks"][1]["cpu_seconds_source"] = "reported"
        p_pad_new["legacy_alias_upgrades"].append({
            "previous_actual_gpuh": new_g2, "previous_cpu_seconds": 500.0,
            "new_actual_gpuh": new_g2, "new_cpu_seconds": 500.0,
            "delta_gpuh": 0.0, "delta_cpu_seconds": 0.0,
            "tasks_delta": [{
                "task_id": "T7B", "previous_actual_gpuh": gpuh_48, "new_actual_gpuh": gpuh_48,
                "delta_gpuh": 0.0, "previous_cpu_seconds": 20.0, "new_cpu_seconds": 60.0,
                "delta_cpu_seconds": 40.0,
            }],
            "note": "r7-p1-1-reply-padded-task-upgrade", "at": "2026-12-26T00:02:00Z",
        })
        bs_pad["by_request_key"][exec_id].update(actual_gpuh=new_g2, reconciled_science_harvest=copy.deepcopy(p_pad_new))
        bs_pad["jobs"][exec_mid].update(actual_gpuh=new_g2, reconciled_science_harvest=copy.deepcopy(p_pad_new))
        self.save(self.state_path, bs_pad)
        q_pad = copy.deepcopy(q_u2)
        q_pad["tasks"][1]["result_sha256"] = sha2_v3
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps(q_pad), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            res_pad_1 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertFalse(res_pad_1["idempotent"])
            self.assertEqual(res_pad_1["delta_gpuh"], 0.0)
            self.assertEqual(res_pad_1["delta_cpu_seconds"], 0.0)
            st_pad_after = general_local.read_state(area)
            synced_slot = next(s for s in st_pad_after["batch"]["items"].values() if s.get("request") == exec_id)
            self.assertEqual(synced_slot["reconciled_science_harvest"], p_pad_new)
            self.assertEqual(
                st_pad_after["requests"][exec_id]["science_harvest_collect"]["legacy_alias_upgrades"],
                p_pad_new["legacy_alias_upgrades"],
            )
            res_pad_2 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertTrue(res_pad_2["idempotent"])

    def test_pr167_pre142_migration_and_close_unstarted_to_accept_full_lifecycle(self):
        """PR #167: pre-PR142 legacy infra proof upgrade + reopen-handoff --close-unstarted-to-accept full lifecycle."""
        import copy
        import os
        import general_local

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def four_arm_plan(packet):
            ans = orig_plan_answer(packet)
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            # 4 arms mirroring NV501-11: reconcile (reported), z02 (legacy pre-PR142), z03 (PR143 infra), z04 (ready)
            ans["plan"]["tasks"] = [dict(base_task, id=k) for k in ("reconcile", "z02", "z03", "z04")]
            ans["execution"] = {
                "reconcile": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
                "z02": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
                "z03": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
                "z04": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
            }
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=four_arm_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-pr167"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # Complete a01 cleanly via model helper (reported, outcome=completed) and advance to a02!
        a01_mid = self.spawned[-1]
        bs0 = self.host._state()
        a01_id = bs0["jobs"][a01_mid]["contract"]["id"]
        a01_att = bs0["jobs"][a01_mid]["attempt_id"]
        self.model(outcome="completed")
        self.host.tick(spawn=self.spawn)
        st_after_a01 = self.ctrl.status(self.topic)
        self.assertEqual(st_after_a01["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertEqual(st_after_a01["batch"]["items"]["reconcile"]["outcome"], "completed")
        self.assertEqual(st_after_a01["batch"]["items"]["z02"]["status"], "requested")
        a01_art_rel = st_after_a01["batch"]["items"]["reconcile"]["artifacts"][0]["path"]
        a01_art_sha = st_after_a01["batch"]["items"]["reconcile"]["artifacts"][0]["sha256"]
        # Give reconcile a realistic non-zero accounted cost + matching done gpu_tasks & Bridge row (mirrors NV501-11 T0211)
        st_a01_cost = general_local.read_state(area)
        st_a01_cost["batch"]["items"]["reconcile"]["cost"]["gpu_hours"] = 0.01
        st_a01_cost["spent"]["gpu_hours"] = round(st_a01_cost["spent"]["gpu_hours"] + 0.01, 6)
        (area / "state.json").write_text(json.dumps(st_a01_cost, indent=2), encoding="utf-8")
        bs_a01_c = self.host._state()
        bs_a01_c["jobs"][a01_mid]["actual_gpuh"] = 0.01
        bs_a01_c["by_request_key"][a01_id]["actual_gpuh"] = 0.01
        self.save(self.state_path, bs_a01_c)
        q_a01 = {
            "id": "T167A1", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "argv_task": a01_id, "rc": 0, "attempts": 1,
            "argv": ["--task", a01_id, "--local-json", a01_art_rel],
            "actual_gpuh": None, "result_sha256": a01_art_sha,
            "attempt_records": [{"attempt": 1, "wall_s": 30.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": a01_id, "attempt": a01_att},
        }

        # Start a02 and settle it using a PRE-PR#142 legacy proof (no mode, float at, no cpu_seconds_source, cpu=0.0, wall_s=18s/cpu_s=17s + partial crash)
        a02_mid = self.spawned[-1]
        bs1 = self.host._state()
        a02_id = bs1["jobs"][a02_mid]["contract"]["id"]
        a02_att = bs1["jobs"][a02_mid]["attempt_id"]
        a02_claim = self.ctrl.start(self.topic, a02_id, a02_att)
        a02_h_rel = f"{a02_claim['workdir']}/measurement.json"
        a02_h_p = self.repo / a02_h_rel
        a02_h_p.parent.mkdir(parents=True, exist_ok=True)
        a02_raw = json.dumps({
            "request": a02_id, "attempt": a02_att, "status": "infrastructure",
            "child_rc": 1, "child_error": "EGL hash assert", "trace": "Traceback...",
            "partial_trials": [{"seed": 1, "sr": 0}], "wall_s": 18.0, "cpu_s": 17.0,
        }).encode("utf-8")
        a02_h_p.write_bytes(a02_raw)
        a02_sha = hashlib.sha256(a02_raw).hexdigest()
        gpuh_9 = round(9.0 / 3600.0, 6)
        pre142_proof = {
            "schema_version": 1, "request": a02_id, "task_ids": ["T167A2"],
            "harvest_sha256": a02_sha, "harvest_sha256_by_task": {"T167A2": a02_sha},
            "harvest_status": "infrastructure", "billed_seconds": 9.0,
            "cpu_seconds": 0.0, "actual_gpuh": gpuh_9,
            "tasks": [{
                "task_id": "T167A2", "node": "l40s-1", "remote_job_id": None,
                "harvest_path": a02_h_rel, "harvest_sha256": a02_sha,
                "harvest_status": "infrastructure", "wall_seconds": None,
                "remote_duration_sec": None, "billed_seconds": 9.0,
                "cpu_seconds": 0.0, "actual_gpuh": gpuh_9,
            }],
            "at": 1798181184.5,
        }
        q_a02 = {
            "id": "T167A2", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "harvest_reconciled": True, "argv_task": a02_id,
            "rc": 0, "attempts": 2, "argv": ["--task", a02_id, "--local-json", a02_h_rel],
            "actual_gpuh": gpuh_9, "result_sha256": a02_sha,
            "attempt_records": [{"attempt": 2, "wall_s": 9.0, "rc": 0, "resumed": False}],
            "codex_general": {"topic": self.topic, "request": a02_id, "attempt": a02_att},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 3, "tasks": [q_a01, q_a02]}), encoding="utf-8")
        bs1 = self.host._state()
        bs1["jobs"][a02_mid].update(status="done", verdict="OK", rc=0, actual_gpuh=gpuh_9, pid=None, worker_pid=None, reconciled_harvest=copy.deepcopy(pre142_proof))
        bs1["by_request_key"][a02_id].update(status="done", verdict="OK", actual_gpuh=gpuh_9, reconciled_harvest=copy.deepcopy(pre142_proof))
        self.save(self.state_path, bs1)

        # Ordinary replay on pre-PR142 proof MUST fail and instruct --upgrade-legacy-aliases
        with self.assertRaisesRegex(ValueError, "pre-PR142 legacy harvest proof"):
            self.host.reconcile_harvest_actual_cost(a02_id, self.repo, apply=False, science=False)
        # Tampering pre-PR142 GPUh below R7 floor (9s -> 0.0025) MUST fail EVEN with --upgrade-legacy-aliases!
        bs_tamp = copy.deepcopy(bs1)
        bs_tamp["by_request_key"][a02_id]["reconciled_harvest"]["tasks"][0]["actual_gpuh"] = 0.0005
        bs_tamp["by_request_key"][a02_id]["reconciled_harvest"]["actual_gpuh"] = 0.0005
        bs_tamp["by_request_key"][a02_id]["actual_gpuh"] = 0.0005
        self.save(self.state_path, bs_tamp)
        q_a02_tamp = dict(q_a02, actual_gpuh=0.0005)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 3, "tasks": [q_a01, q_a02_tamp]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-bills verified GPU cost"):
            self.host.reconcile_harvest_actual_cost(a02_id, self.repo, apply=False, science=False, upgrade_legacy_aliases=True)
        self.save(self.state_path, bs1)
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 3, "tasks": [q_a01, q_a02]}), encoding="utf-8")

        # Put controller state in exact NV501-11 posture: a02 already booked at legacy pre-PR142 cost; a03 just settled via PR143; a04 ready!
        st_cur = general_local.read_state(area)
        st_cur["batch"]["items"]["z02"].update(
            status="not_run", outcome="infrastructure",
            cost={"gpu_hours": gpuh_9, "cpu_seconds": 0.0},
            reason="Host harvest-reconciled actual-cost settlement (infrastructure, tasks=T167A2)",
            harvest_reconciled=True, reconciled_harvest=copy.deepcopy(pre142_proof),
        )
        st_cur["requests"][a02_id]["harvest_reconcile"] = {
            "actual_gpuh": gpuh_9, "cpu_seconds": 0.0, "task_ids": ["T167A2"],
            "harvest_status": "infrastructure", "harvest_sha256": a02_sha, "budget_overrun": False, "at": "2026-12-25T20:50:07Z",
        }
        st_cur["reconciled_harvest_rks"] = [a02_id]
        st_cur["reconciled_harvest_tids"] = ["T167A2"]
        st_cur["spent"]["gpu_hours"] = round(st_cur["spent"]["gpu_hours"] + gpuh_9, 6)
        (area / "state.json").write_text(json.dumps(st_cur, indent=2), encoding="utf-8")

        # Tick advances to spawn a03
        self.host.tick(spawn=self.spawn)
        a03_mid = self.spawned[-1]
        bs2 = self.host._state()
        a03_id = bs2["jobs"][a03_mid]["contract"]["id"]
        a03_att = bs2["jobs"][a03_mid]["attempt_id"]
        a03_claim = self.ctrl.start(self.topic, a03_id, a03_att)
        a03_h_rel = f"{a03_claim['workdir']}/measurement.json"
        a03_h_p = self.repo / a03_h_rel
        a03_h_p.parent.mkdir(parents=True, exist_ok=True)
        a03_raw = json.dumps({
            "request": a03_id, "attempt": a03_att, "status": "infrastructure",
            "child_rc": 1, "child_error": "EGL hash assert", "trace": "Traceback...",
            "partial_trials": [{"seed": 17, "sr": 0}], "wall_s": 12.0, "cpu_s": 11.0,
        }).encode("utf-8")
        a03_h_p.write_bytes(a03_raw)
        a03_sha = hashlib.sha256(a03_raw).hexdigest()
        q_a03 = {
            "id": "T167A3", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "argv_task": a03_id, "rc": 0, "attempts": 1,
            "argv": ["--task", a03_id, "--local-json", a03_h_rel],
            "actual_gpuh": None, "result_sha256": a03_sha,
            "attempt_records": [{"attempt": 1, "wall_s": 12.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": a03_id, "attempt": a03_att},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 4, "tasks": [q_a01, q_a02, q_a03]}), encoding="utf-8")
        bs2["jobs"][a03_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, actual_gpuh=None, pid=None, worker_pid=None)
        bs2["by_request_key"][a03_id].update(status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None)
        self.save(self.state_path, bs2)
        # Closed engineering review on a03 (snapshot has a01=reported, a02=not_run legacy, a03=started, a04=ready!)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{a03_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        res_sha = hashlib.sha256((area / "codex_result.json").read_bytes()).hexdigest()
        handoff_sha = hashlib.sha256((area / "codex_handoff.json").read_bytes()).hexdigest()

        # Prepare manager approval (bound to a03 + result_sha + protocol_amendment, mirrors NV501-11 exec0009 approval)
        st_ap = self.ctrl.status(self.topic)
        dir_name = st_ap["pack"]["direction"]
        dir_sess = self.ctrl.direction_session(st_ap)
        a03_req_sha = st_ap["requests"][a03_id]["request_sha256"]
        ap_dir = self.queue / "general_recoveries" / self.topic
        ap_dir.mkdir(parents=True, exist_ok=True)
        ap_path = ap_dir / "plan_a_reopen.json"
        ap_obj = {
            "status": "APPROVED", "issued_by": "idea-manager", "topic": self.topic,
            "generation": st_ap["generation"],
            "direction": dir_name, "direction_session": dir_sess,
            "request": a03_id, "request_sha256": a03_req_sha,
            "result_sha256": res_sha, "handoff_sha256": handoff_sha,
            "zero_side_effect_verified": False,
            "source": "Plan A: keep a01, close old a04, fix loss scaling bug",
            "unavailable": "a03 crashed with partial_trials and sum-vs-mean bug",
            "protocol_amendment": "Plan A: eval K1 then fix sum->mean before running K2.",
        }
        ap_raw = json.dumps(ap_obj).encode("utf-8")
        ap_path.write_bytes(ap_raw)
        ap_rec = {"path": f"general_recoveries/{self.topic}/plan_a_reopen.json", "sha256": hashlib.sha256(ap_raw).hexdigest()}
        dir_env = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": dir_name,
            "AUTO_RESEARCH_DIRECTION_SESSION": dir_sess,
        }

        # Guard 1: While a03 is still started, --close-unstarted-to-accept MUST reject!
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "collected or harvest-reconciled first"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_rec, close_unstarted_to_accept=True)

        # Settle a03 via PR143 reconcile-harvest + G reconcile
        self.host.reconcile_harvest_actual_cost(a03_id, self.repo, apply=True, science=False)
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.reconcile(self.topic, a03_id, harvest_reconciled=True)

        # Guard 2b: Before manager escalation, ops_recover MUST refuse partial crash artifacts and escalate to scientific review!
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "partial crash artifacts"):
                self.ctrl.ops_recover(self.topic, self.due, "must escalate partial crash batch")

        # Guard 2: Without --close-unstarted-to-accept, standard reopen_handoff STILL rejects reported batch!
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "cannot archive batch with already reported items"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_rec)

        # Guard 3: Before upgrading legacy pre-PR142 a02, --close-unstarted-to-accept MUST reject a02 directly!
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "is not settled on Bridge/controller"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_rec, close_unstarted_to_accept=True)

        # Upgrade pre-PR142 a02 on Bridge, then verify unsynced controller is blocked until G sync-harvest-upgrade!
        up_a02 = self.host.reconcile_harvest_actual_cost(a02_id, self.repo, apply=True, science=False, upgrade_legacy_aliases=True, note="migrate-a02")
        self.assertAlmostEqual(up_a02["proof"]["actual_gpuh"], round(18.0 / 3600.0, 6), places=6)
        self.assertAlmostEqual(up_a02["proof"]["cpu_seconds"], 17.0, places=3)
        self.assertEqual(up_a02["proof"]["mode"], "infrastructure")
        self.assertEqual(up_a02["proof"]["cpu_seconds_source"], "reported")
        self.assertTrue(up_a02["proof"].get("contains_partial_artifacts"))
        self.assertEqual(up_a02["proof"].get("partial_artifact_keys"), ["partial_trials"])
        self.assertEqual(up_a02["proof"]["tasks"][0].get("partial_artifact_keys"), ["partial_trials"])
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "sync-harvest-upgrade"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_rec, close_unstarted_to_accept=True)

        # Sync a02 upgrade into controller (books +0.0025 GPUh / +17s CPU)
        with mock.patch.dict(os.environ, mon_env):
            sync_a02 = self.ctrl.sync_harvest_upgrade(self.topic, a02_id)
        self.assertAlmostEqual(sync_a02["delta_gpuh"], round(9.0 / 3600.0, 6), places=6)
        self.assertAlmostEqual(sync_a02["delta_cpu_seconds"], 17.0, places=3)
        spent_before = copy.deepcopy(general_local.read_state(area)["spent"])

        # Guard 4: Approval without protocol_amendment & without close_unstarted_to_accept=true MUST be rejected,
        # EVEN when state already carries a stale historical active_protocol_amendment from an earlier reopen (R2-P1-1)!
        ap_no_am = dict(ap_obj)
        ap_no_am.pop("protocol_amendment")
        ap_no_am_p = ap_dir / "no_amend.json"
        ap_no_am_raw = json.dumps(ap_no_am).encode("utf-8")
        ap_no_am_p.write_bytes(ap_no_am_raw)
        ap_no_am_rec = {"path": f"general_recoveries/{self.topic}/no_amend.json", "sha256": hashlib.sha256(ap_no_am_raw).hexdigest()}
        st_stale_am = general_local.read_state(area)
        st_stale_am["active_protocol_amendment"] = "Stale historical amendment from earlier reopen"
        (area / "state.json").write_text(json.dumps(st_stale_am, indent=2), encoding="utf-8")
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "requires manager approval with close_unstarted_to_accept=true"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_no_am_rec, close_unstarted_to_accept=True)
        st_stale_am.pop("active_protocol_amendment", None)
        (area / "state.json").write_text(json.dumps(st_stale_am, indent=2), encoding="utf-8")

        # Positive full lifecycle: reopen-handoff --close-unstarted-to-accept closes a04 -> arms read-only accept!
        with mock.patch.dict(os.environ, dir_env):
            res_close = self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_rec, close_unstarted_to_accept=True)
        self.assertEqual(res_close["mode"], "close_unstarted_to_accept")
        self.assertEqual(res_close["closed_ready_items"], ["z04"])
        st_after = general_local.read_state(area)
        self.assertEqual(st_after["spent"], spent_before)  # ZERO double counting!
        self.assertEqual(st_after["batch"]["items"]["reconcile"]["status"], "reported")
        self.assertEqual(st_after["batch"]["items"]["z04"]["status"], "not_run")
        acc_id = st_after["pending_acceptance"]
        self.assertTrue(acc_id)
        acc_pkt = json.loads((self.repo / st_after["requests"][acc_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(acc_pkt.get("protocol_amendment"), ap_obj["protocol_amendment"])

        # Verify follow-on ops_recover (accept_only) works cleanly if the newly armed accept request stalls!
        self.host.tick(spawn=self.spawn)
        acc_mid = self.spawned[-1]
        bs_ac = self.host._state()
        bs_ac["jobs"][acc_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs_ac["by_request_key"][acc_id].update(status="reconcile_needed", verdict="BLOCKED")
        self.save(self.state_path, bs_ac)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{acc_id}: Transient read-only accept stall",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            rec_acc = self.ctrl.ops_recover(self.topic, self.due, "recover accept after close_unstarted_to_accept")
        self.assertEqual(rec_acc["mode"], "accept_only")

        # Complete accept cleanly -> verify a01 enters history[] & advance() auto-plans with Plan A amendment!
        self.host.tick(spawn=self.spawn)
        self.model(decision="continue")
        self.host.tick(spawn=self.spawn)
        st_next = general_local.read_state(area)
        self.assertIsNone(st_next["batch"])
        self.assertEqual(len(st_next["history"]), 1)
        self.assertEqual(st_next["history"][-1]["items"]["reconcile"]["outcome"], "completed")
        self.assertEqual(st_next["history"][-1]["items"]["z04"]["status"], "not_run")
        next_plan_id = st_next["pending_plan"]
        self.assertTrue(next_plan_id)
        next_plan_pkt = json.loads((self.repo / st_next["requests"][next_plan_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(next_plan_pkt.get("protocol_amendment"), ap_obj["protocol_amendment"])

    def test_pr166_r2_m2_m3_sf1_sf2_sf3_closure(self):
        """PR #166 R2 regressions closing remote R1-M2, R1-M3, SF-1, SF-2, SF-3."""
        import copy
        import os
        import general_local

        # SF-3: storage.summary="" allowed without conflict; _has_verified_crash_evidence handles returncode/exit_code & empty-string fallbacks
        self.assertTrue(self.host._is_valid_storage_diagnostic({"summary": "", "free_bytes": 1024}))
        self.assertFalse(self.host._is_valid_storage_diagnostic({"summary": {"sr": 0.9}}))
        self.assertNotIn("summary", self.host.HARVEST_STORAGE_TOP_KEYS)
        self.assertTrue(self.host._has_verified_crash_evidence(
            {"returncode": 1, "trace": "", "traceback": "Traceback (most recent call last):\nErr", "child_error": "", "error": "OOM"},
            "infrastructure",
        ))
        self.assertTrue(self.host._has_verified_crash_evidence(
            {"exit_code": 2, "trace": "Traceback...", "error": "disk full"},
            "failed",
        ))
        self.assertFalse(self.host._has_verified_crash_evidence(
            {"returncode": 0, "traceback": "Traceback...", "error": "none"},
            "infrastructure",
        ))

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_one_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.9, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_one_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        exec_mid = self.spawned[-1]
        bs = self.host._state()
        exec_id = bs["jobs"][exec_mid]["contract"]["id"]
        att_id = bs["jobs"][exec_mid]["attempt_id"]
        claimed = self.ctrl.start(self.topic, exec_id, att_id)
        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-r2"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        # SF-1: done + resumed=True + empty wall aliases (verified_exec_s=0) MUST enforce sum(positive_rec_walls) in BOTH ensure_gpu_available & verify_collected_gpu_cost!
        sf1_rel = f"{claimed['workdir']}/sf1_no_wall.json"
        sf1_p = self.repo / sf1_rel
        sf1_p.parent.mkdir(parents=True, exist_ok=True)
        sf1_raw = json.dumps({"status": "completed", "metrics": {"sr": 0.8}}).encode("utf-8")
        sf1_p.write_bytes(sf1_raw)
        sf1_sha = hashlib.sha256(sf1_raw).hexdigest()
        bs_sf1 = self.host._state()
        bs_sf1["jobs"][exec_mid].update(status="done", verdict="OK", rc=0, actual_gpuh=0.001, pid=None, worker_pid=None)
        bs_sf1["by_request_key"][exec_id].update(status="done", verdict="OK", actual_gpuh=0.001)
        self.save(self.state_path, bs_sf1)
        q_sf1 = {
            "id": "TSF1", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "argv_task": exec_id, "rc": 0, "attempts": 1,
            "argv": ["--task", exec_id, "--local-json", sf1_rel],
            "actual_gpuh": None, "result_sha256": sf1_sha,
            "attempt_records": [{"attempt": 1, "wall_s": 360.0, "rc": 0, "resumed": True}],  # 0.10 GPUh!
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 2, "tasks": [q_sf1]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "under-reports verified GPU execution minimum"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, exec_id, required=True, accounted_gpu_hours=0.001)
        from general_bridge import ResourceCostMismatch
        with self.assertRaisesRegex(ResourceCostMismatch, "exceeds self-reported gpuh"):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, exec_id, 0.001, budget_gpu_hours=0.9)

        # R1-M2: Multi-task tampered proof cpu_seconds < sum(tp["cpu_seconds"]) AND stripped contains_partial_artifacts MUST fail _row_is_verified_reconciled_harvest!
        m2_h1_rel = f"{claimed['workdir']}/m2_1.json"
        m2_h2_rel = f"{claimed['workdir']}/m2_2.json"
        m2_h1_raw = json.dumps({
            "request": exec_id, "status": "infrastructure",
            "child_rc": 1, "trace": "Traceback...", "child_error": "crash",
            "partial_trials": [{"seed": 1}], "wall_s": 18.0, "cpu_s": 15.0,
        }).encode("utf-8")
        m2_h2_raw = json.dumps({"request": exec_id, "status": "infrastructure", "wall_s": 18.0, "cpu_s": 15.0}).encode("utf-8")
        (self.repo / m2_h1_rel).write_bytes(m2_h1_raw)
        (self.repo / m2_h2_rel).write_bytes(m2_h2_raw)
        m2_sha1 = hashlib.sha256(m2_h1_raw).hexdigest()
        m2_sha2 = hashlib.sha256(m2_h2_raw).hexdigest()
        g18 = round(18.0 / 3600.0, 6)
        good_m2_proof = {
            "schema_version": 1, "mode": "infrastructure", "request": exec_id,
            "task_ids": ["TM2A", "TM2B"], "harvest_sha256": "",
            "harvest_sha256_by_task": {"TM2A": m2_sha1, "TM2B": m2_sha2},
            "harvest_status": "infrastructure", "billed_seconds": 36.0,
            "cpu_seconds": 30.0, "cpu_seconds_source": "reported",
            "actual_gpuh": round(2 * g18, 6), "contains_partial_artifacts": True,
            "tasks": [
                {
                    "task_id": "TM2A", "harvest_path": m2_h1_rel, "harvest_sha256": m2_sha1,
                    "harvest_status": "infrastructure", "billed_seconds": 18.0,
                    "cpu_seconds": 15.0, "cpu_seconds_source": "reported", "actual_gpuh": g18,
                    "contains_partial_artifacts": True,
                },
                {
                    "task_id": "TM2B", "harvest_path": m2_h2_rel, "harvest_sha256": m2_sha2,
                    "harvest_status": "infrastructure", "billed_seconds": 18.0,
                    "cpu_seconds": 15.0, "cpu_seconds_source": "reported", "actual_gpuh": g18,
                },
            ],
        }
        q_m2a = {
            "id": "TM2A", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "harvest_reconciled": True, "argv_task": exec_id,
            "rc": 0, "attempts": 1, "argv": ["--task", exec_id, "--local-json", m2_h1_rel],
            "actual_gpuh": g18, "result_sha256": m2_sha1,
            "attempt_records": [{"attempt": 1, "wall_s": 18.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
        }
        q_m2b = {
            "id": "TM2B", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "harvest_reconciled": True, "argv_task": exec_id,
            "rc": 0, "attempts": 1, "argv": ["--task", exec_id, "--local-json", m2_h2_rel],
            "actual_gpuh": g18, "result_sha256": m2_sha2,
            "attempt_records": [{"attempt": 1, "wall_s": 18.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": exec_id, "attempt": att_id},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(json.dumps({"version": 1, "next": 3, "tasks": [q_m2a, q_m2b]}), encoding="utf-8")
        bs_m2 = self.host._state()
        bs_m2["jobs"][exec_mid].update(status="done", actual_gpuh=good_m2_proof["actual_gpuh"], reconciled_harvest=copy.deepcopy(good_m2_proof))
        bs_m2["by_request_key"][exec_id].update(status="done", actual_gpuh=good_m2_proof["actual_gpuh"], reconciled_harvest=copy.deepcopy(good_m2_proof))
        self.save(self.state_path, bs_m2)
        self.assertTrue(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_m2a, exec_id))

        # Tamper aggregate cpu_seconds 30 -> 20 (< 15 + 15) -> MUST fail!
        bs_bad_cpu = copy.deepcopy(bs_m2)
        bs_bad_cpu["by_request_key"][exec_id]["reconciled_harvest"]["cpu_seconds"] = 20.0
        bs_bad_cpu["jobs"][exec_mid]["reconciled_harvest"]["cpu_seconds"] = 20.0
        self.save(self.state_path, bs_bad_cpu)
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_m2a, exec_id))

        # Strip contains_partial_artifacts while disk JSON has partial_trials -> MUST fail!
        bs_strip = copy.deepcopy(bs_m2)
        bs_strip["by_request_key"][exec_id]["reconciled_harvest"].pop("contains_partial_artifacts")
        bs_strip["by_request_key"][exec_id]["reconciled_harvest"]["tasks"][0].pop("contains_partial_artifacts")
        bs_strip["jobs"][exec_mid]["reconciled_harvest"] = copy.deepcopy(bs_strip["by_request_key"][exec_id]["reconciled_harvest"])
        self.save(self.state_path, bs_strip)
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_m2a, exec_id))

        # R1-M3: Bridge already upgraded -> reconcile/archive propagates legacy_alias_upgrades -> tail-anchored sync_harvest_upgrade succeeds & becomes idempotent; AND _assert_booked_harvest_matches catches unsynced 0-agg-delta upgrade!
        up_list = [{
            "previous_actual_gpuh": round(g18, 6), "previous_cpu_seconds": 15.0,
            "new_actual_gpuh": good_m2_proof["actual_gpuh"], "new_cpu_seconds": 30.0,
            "delta_gpuh": g18, "delta_cpu_seconds": 15.0,
            "tasks_delta": [{"task_id": "TM2B", "previous_actual_gpuh": 0.0, "new_actual_gpuh": g18, "delta_gpuh": g18,
                             "previous_cpu_seconds": 0.0, "new_cpu_seconds": 15.0, "delta_cpu_seconds": 15.0}],
            "note": "r1-m3", "at": "2026-12-26T00:00:00Z",
        }]
        bs_m3 = copy.deepcopy(bs_m2)
        bs_m3["by_request_key"][exec_id]["reconciled_harvest"]["legacy_alias_upgrades"] = copy.deepcopy(up_list)
        bs_m3["jobs"][exec_mid]["reconciled_harvest"]["legacy_alias_upgrades"] = copy.deepcopy(up_list)
        self.save(self.state_path, bs_m3)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc=-10)",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            rec_m3 = self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)
        self.assertEqual(rec_m3["harvest_reconcile"].get("legacy_alias_upgrades"), up_list)
        # Re-syncing after reconcile already propagated legacy_alias_upgrades MUST be idempotent=True!
        with mock.patch.dict(os.environ, mon_env):
            sy_m3 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
        self.assertTrue(sy_m3["idempotent"])

        # Simulate unsynced 0-agg-delta upgrade appended on Bridge -> _assert_booked_harvest_matches MUST reject!
        up_list_2 = copy.deepcopy(up_list) + [{
            "previous_actual_gpuh": good_m2_proof["actual_gpuh"], "previous_cpu_seconds": 30.0,
            "new_actual_gpuh": good_m2_proof["actual_gpuh"], "new_cpu_seconds": 30.0,
            "delta_gpuh": 0.0, "delta_cpu_seconds": 0.0,
            "tasks_delta": [{"task_id": "TM2A", "previous_actual_gpuh": g18, "new_actual_gpuh": g18, "delta_gpuh": 0.0,
                             "previous_cpu_seconds": 15.0, "new_cpu_seconds": 15.002, "delta_cpu_seconds": 0.002}],
            "note": "0-agg-delta", "at": "2026-12-26T00:01:00Z",
        }]
        st_m3 = general_local.read_state(area)
        with self.assertRaisesRegex(ValueError, "unsynced Bridge legacy_alias_upgrades"):
            general_local._assert_booked_harvest_matches(
                st_m3, exec_id, good_m2_proof["actual_gpuh"], 30.0, host_upgrades=up_list_2
            )

        # Simulate Path A2: reopened_batches direct archive booked upgraded cost WITHOUT legacy_alias_upgrades -> tail-anchored sync backfills then becomes idempotent!
        st_a2 = copy.deepcopy(st_m3)
        st_a2["requests"][exec_id].pop("harvest_reconcile", None)
        orig_b = copy.deepcopy(st_a2["batch"])
        for s_b in orig_b["items"].values():
            s_b.pop("reconciled_harvest", None)
        st_a2["batch"] = None
        st_a2["reopened_batches"] = [{
            "reopen_index": 1, "after_history_len": 0, "batch": orig_b,
            "reconciled_actual_costs": {
                exec_id: {"actual_gpuh": good_m2_proof["actual_gpuh"], "cpu_seconds": 30.0,
                          "task_ids": ["TM2A", "TM2B"], "harvest_status": "infrastructure"}
            },
        }]
        (area / "state.json").write_text(json.dumps(st_a2, indent=2), encoding="utf-8")
        with mock.patch.dict(os.environ, mon_env):
            sy_a2_1 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertFalse(sy_a2_1["idempotent"])
            self.assertEqual(sy_a2_1["delta_gpuh"], 0.0)
            sy_a2_2 = self.ctrl.sync_harvest_upgrade(self.topic, exec_id)
            self.assertTrue(sy_a2_2["idempotent"])

        # SF-2 / R2-N1: legacy_done_null_cost MUST reject verdict='OK' or outcome='completed' in BOTH _verify_null_cost_replies AND ctrl.reconcile!
        req_rec = st_m3["requests"][exec_id]
        par_rp = (self.repo / req_rec["request"]).with_name("reply.json")
        bad_leg = {
            "id": exec_id, "verdict": "OK", "gpuh": None,
            "kind": req_rec["kind"], "attempt_id": att_id, "evidence_digest": req_rec["evidence_digest"],
            "general": {"role": "execution", "packet_sha256": req_rec["packet"]["sha256"], "outcome": "infrastructure", "cpu_seconds": None},
        }
        bad_raw = json.dumps(bad_leg).encode("utf-8")
        par_rp.write_bytes(bad_raw)
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.ctrl._verify_null_cost_replies(
                req_rec, exec_id, att_id,
                allowed_outcomes={"infrastructure", "not_run"},
                override_allowed=True,
                err_no_override="no", err_invalid="invalid", redirect_label="test",
                expected_parent_sha=hashlib.sha256(bad_raw).hexdigest(),
                legacy_done_null_cost=True,
            )
        # End-to-end ctrl.reconcile(..., harvest_reconciled=True) rejecting legacy_done_null_cost + outcome='completed'
        bad_comp = copy.deepcopy(bad_leg)
        bad_comp["verdict"] = "BLOCKED"
        bad_comp["general"]["outcome"] = "completed"
        bad_comp_raw = json.dumps(bad_comp).encode("utf-8")
        par_rp.write_bytes(bad_comp_raw)
        bad_comp_sha = hashlib.sha256(bad_comp_raw).hexdigest()
        st_leg_rec = copy.deepcopy(st_m3)
        st_leg_rec["batch"]["items"]["reconcile"] = {
            k: v for k, v in st_leg_rec["batch"]["items"]["reconcile"].items()
            if k not in ("harvest_reconciled", "reconciled_harvest", "cost", "reason", "outcome")
        }
        st_leg_rec["batch"]["items"]["reconcile"]["status"] = "started"
        st_leg_rec["requests"][exec_id].pop("harvest_reconcile", None)
        st_leg_rec["reconciled_harvest_rks"] = []
        st_leg_rec["reconciled_harvest_tids"] = []
        (area / "state.json").write_text(json.dumps(st_leg_rec, indent=2), encoding="utf-8")
        bs_leg = copy.deepcopy(bs_m2)
        bs_leg["jobs"][exec_mid]["reply_sha256"] = bad_comp_sha
        bs_leg["by_request_key"][exec_id]["reconciled_harvest"]["legacy_done_null_cost"] = True
        bs_leg["by_request_key"][exec_id]["reconciled_harvest"]["null_cost_reply_override"] = True
        bs_leg["jobs"][exec_mid]["reconciled_harvest"] = copy.deepcopy(bs_leg["by_request_key"][exec_id]["reconciled_harvest"])
        self.save(self.state_path, bs_leg)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "reply\\.json|unverified|complete-cost"):
                self.ctrl.reconcile(self.topic, exec_id, harvest_reconciled=True)

    def test_pr166_r3_m1_to_m4_and_sf1_to_sf4_closure(self):
        """PR #166 R3 regressions closing R2-M1..M4, R2-SF1..SF4, R2-N2."""
        import copy
        import os
        import general_local
        from general_bridge import ResourceCostMismatch

        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def three_item_plan(packet):
            ans = orig_plan_answer(packet)
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            ans["plan"]["tasks"] = [dict(base_task, id=k) for k in ("reconcile", "z02", "z03")]
            ans["execution"] = {
                "reconcile": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
                "z02": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
                "z03": dict(base_exec, budget={"gpu_hours": 0.15, "cpu_seconds": 20}),
            }
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=three_item_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()  # sign 3-item plan -> arms 'reconcile'

        # Complete item 1 ('reconcile') cleanly -> arms 'z02'
        self.model(outcome="completed")
        self.host.tick(spawn=self.spawn)

        area = self.ctrl.path(self.topic)
        mon_cid = "mon-cid-r3"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        st_dir = self.ctrl.status(self.topic)
        dir_name = st_dir["pack"]["direction"]
        dir_sess = self.ctrl.direction_session(st_dir)
        dir_env = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": dir_name,
            "AUTO_RESEARCH_DIRECTION_SESSION": dir_sess,
        }

        # z02 starts and fails with partial crash artifacts -> harvest-reconcile
        z02_mid = self.spawned[-1]
        bs = self.host._state()
        z02_id = bs["jobs"][z02_mid]["contract"]["id"]
        z02_att = bs["jobs"][z02_mid]["attempt_id"]
        z02_cl = self.ctrl.start(self.topic, z02_id, z02_att)
        z02_rel = f"{z02_cl['workdir']}/z02_partial.json"
        (self.repo / z02_rel).parent.mkdir(parents=True, exist_ok=True)
        z02_raw = json.dumps({
            "request": z02_id, "status": "infrastructure",
            "child_rc": 1, "trace": "Traceback...", "child_error": "OOM",
            "partial_trials": [{"seed": 1}], "wall_s": 18.0, "cpu_s": 16.0,
        }).encode("utf-8")
        (self.repo / z02_rel).write_bytes(z02_raw)
        z02_sha = hashlib.sha256(z02_raw).hexdigest()
        bs["jobs"][z02_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs["by_request_key"][z02_id].update(status="reconcile_needed", verdict="BLOCKED")
        self.save(self.state_path, bs)
        q_z02 = {
            "id": "TR3Z02", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "argv_task": z02_id, "rc": 0, "attempts": 1,
            "argv": ["--task", z02_id, "--local-json", z02_rel],
            "actual_gpuh": None, "result_sha256": z02_sha,
            "attempt_records": [{"attempt": 1, "wall_s": 18.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": z02_id, "attempt": z02_att},
        }
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [q_z02]}), encoding="utf-8"
        )
        self.host.reconcile_harvest_actual_cost(z02_id, self.repo, apply=True, science=False, note="r3-z02")
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{z02_id}: host-verified infrastructure harvest settled",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            self.ctrl.reconcile(self.topic, z02_id, harvest_reconciled=True)

        # R2-SF1 checks on _row_is_verified_reconciled_harvest: missing mode, status mismatch, invalid empty status
        q_z02_done = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))["tasks"][0]
        self.assertTrue(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_z02_done, z02_id))
        bs_good = self.host._state()
        bs_nomode = copy.deepcopy(bs_good)
        bs_nomode["by_request_key"][z02_id]["reconciled_harvest"].pop("mode")
        bs_nomode["jobs"][z02_mid]["reconciled_harvest"].pop("mode")
        self.save(self.state_path, bs_nomode)
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_z02_done, z02_id))
        bs_badst = copy.deepcopy(bs_good)
        bs_badst["by_request_key"][z02_id]["reconciled_harvest"]["tasks"][0]["harvest_status"] = "failed"
        bs_badst["jobs"][z02_mid]["reconciled_harvest"]["tasks"][0]["harvest_status"] = "failed"
        self.save(self.state_path, bs_badst)
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_z02_done, z02_id))
        # Empty status without early_stage_error marker -> rejected
        z02_empty_raw = json.dumps({"request": z02_id, "stage": "init", "error": "boom", "wall_s": 18.0, "cpu_s": 16.0}).encode("utf-8")
        (self.repo / z02_rel).write_bytes(z02_empty_raw)
        z02_empty_sha = hashlib.sha256(z02_empty_raw).hexdigest()
        q_empty = copy.deepcopy(q_z02_done)
        q_empty["result_sha256"] = z02_empty_sha
        bs_emp = copy.deepcopy(bs_good)
        bs_emp["by_request_key"][z02_id]["reconciled_harvest"]["harvest_sha256"] = z02_empty_sha
        bs_emp["by_request_key"][z02_id]["reconciled_harvest"]["harvest_sha256_by_task"] = {"TR3Z02": z02_empty_sha}
        bs_emp["by_request_key"][z02_id]["reconciled_harvest"]["tasks"][0]["harvest_sha256"] = z02_empty_sha
        bs_emp["by_request_key"][z02_id]["reconciled_harvest"].pop("contains_partial_artifacts", None)
        bs_emp["by_request_key"][z02_id]["reconciled_harvest"]["tasks"][0].pop("contains_partial_artifacts", None)
        bs_emp["jobs"][z02_mid]["reconciled_harvest"] = copy.deepcopy(bs_emp["by_request_key"][z02_id]["reconciled_harvest"])
        self.save(self.state_path, bs_emp)
        self.assertFalse(self.ctrl.bridge._row_is_verified_reconciled_harvest(q_empty, z02_id))
        # Restore valid z02 file & Bridge state
        (self.repo / z02_rel).write_bytes(z02_raw)
        self.save(self.state_path, bs_good)

        # R2-SF4 checks: malformed non-dict attempt_record rejected in BOTH ensure_gpu_available & verify_collected_gpu_cost;
        # AND tampered pre-PR142 proof with zeroed explicit cpu_seconds rejected under --upgrade-legacy-aliases!
        st_now = general_local.read_state(area)
        a01_id = st_now["batch"]["items"]["reconcile"]["request"]
        q_bad_rec = {
            "id": "TBADREC", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "argv_task": a01_id, "rc": 0, "attempts": 1,
            "argv": ["--task", a01_id, "--local-json", z02_rel],
            "actual_gpuh": None, "result_sha256": z02_sha,
            "attempt_records": ["corrupt-non-dict"],
        }
        orig_tasks_raw = (self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8")
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 3, "tasks": [q_z02_done, q_bad_rec]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "malformed attempt_record"):
            self.ctrl.bridge.ensure_gpu_available(self.topic, a01_id, required=True, accounted_gpu_hours=0.1)
        with self.assertRaisesRegex(ResourceCostMismatch, "malformed attempt_record"):
            self.ctrl.bridge.verify_collected_gpu_cost(self.topic, a01_id, 0.1, budget_gpu_hours=0.9)
        (self.state_path.parent / "gpu_tasks.json").write_text(orig_tasks_raw, encoding="utf-8")

        # Tampered pre-PR142 cpu_seconds (0.0 < explicit cpu_seconds 16.0) MUST be rejected by --upgrade-legacy-aliases!
        z02_expl_raw = json.dumps({
            "request": z02_id, "status": "infrastructure",
            "child_rc": 1, "trace": "Traceback...", "child_error": "OOM",
            "partial_trials": [{"seed": 1}], "wall_seconds": 18.0, "cpu_seconds": 16.0,
        }).encode("utf-8")
        (self.repo / z02_rel).write_bytes(z02_expl_raw)
        z02_expl_sha = hashlib.sha256(z02_expl_raw).hexdigest()
        q_expl = copy.deepcopy(q_z02_done)
        q_expl["result_sha256"] = z02_expl_sha
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 2, "tasks": [q_expl]}), encoding="utf-8"
        )
        bs_tamp_pre = copy.deepcopy(bs_good)
        rh_tamp = bs_tamp_pre["by_request_key"][z02_id]["reconciled_harvest"]
        rh_tamp.pop("mode", None)
        rh_tamp.pop("cpu_seconds_source", None)
        rh_tamp["at"] = 1797800000.0
        rh_tamp["cpu_seconds"] = 0.0
        rh_tamp["harvest_sha256"] = z02_expl_sha
        rh_tamp["harvest_sha256_by_task"] = {"TR3Z02": z02_expl_sha}
        rh_tamp["tasks"][0].pop("cpu_seconds_source", None)
        rh_tamp["tasks"][0]["cpu_seconds"] = 0.0
        rh_tamp["tasks"][0]["harvest_sha256"] = z02_expl_sha
        bs_tamp_pre["jobs"][z02_mid]["reconciled_harvest"] = copy.deepcopy(rh_tamp)
        self.save(self.state_path, bs_tamp_pre)
        with self.assertRaisesRegex(ValueError, "under-bills verified CPU cost"):
            self.host.reconcile_harvest_actual_cost(z02_id, self.repo, apply=True, science=False, upgrade_legacy_aliases=True, note="tamp-cpu")
        (self.repo / z02_rel).write_bytes(z02_raw)
        (self.state_path.parent / "gpu_tasks.json").write_text(orig_tasks_raw, encoding="utf-8")
        self.save(self.state_path, bs_good)

        # R2-M3 checks: conflicting result_sha256/handoff_sha256 AND explicit_ap_route without current result_sha256!
        res_path = area / "codex_result.json"
        res_sha_1 = hashlib.sha256(res_path.read_bytes()).hexdigest()
        handoff_sha_1 = general_local.read_state(area)["local_handoff"]
        ap_dir = self.queue / "general_recoveries" / self.topic
        ap_dir.mkdir(parents=True, exist_ok=True)

        def write_ap(name, payload):
            p = ap_dir / name
            raw = json.dumps(payload).encode("utf-8")
            p.write_bytes(raw)
            return {"path": f"general_recoveries/{self.topic}/{name}", "sha256": hashlib.sha256(raw).hexdigest()}

        base_ap = {
            "status": "APPROVED", "issued_by": "idea-manager", "topic": self.topic,
            "generation": general_local.read_state(area)["generation"],
            "direction": dir_name, "direction_session": dir_sess,
            "source": "im-r3", "unavailable": "partial crash adjudication",
        }
        # 3a: explicit_ap_route bound to z02 request WITHOUT current result_sha256 -> MUST reject!
        ap_no_rsha = write_ap("m3_no_rsha.json", dict(
            base_ap, request=z02_id, request_sha256=st_now["requests"][z02_id]["request_sha256"],
            route_to_acceptance=True,
        ))
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "bound to current codex_result.json result_sha256"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_no_rsha, close_unstarted_to_accept=True)
        # 3b: explicit_ap_route bound to z02 request WITH STALE result_sha256 -> MUST reject globally!
        ap_stale_rsha = write_ap("m3_stale_rsha.json", dict(
            base_ap, request=z02_id, request_sha256=st_now["requests"][z02_id]["request_sha256"],
            route_to_acceptance=True, result_sha256="0" * 64,
        ))
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "result_sha256 does not match current codex_result.json"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_stale_rsha, close_unstarted_to_accept=True)
        # 3c: conflicting handoff_sha256 -> MUST reject globally!
        ap_bad_hsha = write_ap("m3_bad_hsha.json", dict(
            base_ap, result_sha256=res_sha_1, handoff_sha256="f" * 64, close_unstarted_to_accept=True,
        ))
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "handoff_sha256 does not match active local_handoff"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_bad_hsha, close_unstarted_to_accept=True)

        # R2-SF2 check: seed old amendment on disk codex_handoff.json & state, then reopen with clear_protocol_amendment=True + close_unstarted_to_accept=True
        # Verify the newly armed accept packet does NOT resurrect the cleared old amendment!
        ho_p = area / "codex_handoff.json"
        ho_obj = json.loads(ho_p.read_text(encoding="utf-8"))
        ho_obj["protocol_amendment"] = "OLD_STALE_AMENDMENT_MUST_CLEAR"
        ho_raw = json.dumps(ho_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ho_p.write_bytes(ho_raw)
        new_ho_sha = hashlib.sha256(ho_raw).hexdigest()
        st_sf2 = general_local.read_state(area)
        st_sf2["local_handoff"] = new_ho_sha
        st_sf2["active_protocol_amendment"] = "OLD_STALE_AMENDMENT_MUST_CLEAR"
        for _r_obj in st_sf2["requests"].values():
            if _r_obj.get("local_handoff") == handoff_sha_1:
                _r_obj["local_handoff"] = new_ho_sha
        (area / "state.json").write_text(json.dumps(st_sf2, indent=2), encoding="utf-8")
        res_obj_sf2 = json.loads(res_path.read_text(encoding="utf-8"))
        res_obj_sf2["handoff_sha256"] = new_ho_sha
        res_raw_sf2 = json.dumps(res_obj_sf2, indent=2).encode("utf-8")
        res_path.write_bytes(res_raw_sf2)
        res_sha_sf2 = hashlib.sha256(res_raw_sf2).hexdigest()

        ap_clear = write_ap("sf2_clear.json", dict(
            base_ap, result_sha256=res_sha_sf2, handoff_sha256=new_ho_sha,
            close_unstarted_to_accept=True, clear_protocol_amendment=True,
        ))
        with mock.patch.dict(os.environ, dir_env):
            r_clear = self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_clear, close_unstarted_to_accept=True)
        self.assertEqual(r_clear["closed_ready_items"], ["z03"])
        st_after_c = general_local.read_state(area)
        # R2-M1: closed unstarted z03 MUST carry outcome='not_run'
        self.assertEqual(st_after_c["batch"]["items"]["z03"]["status"], "not_run")
        self.assertEqual(st_after_c["batch"]["items"]["z03"]["outcome"], "not_run")
        self.assertIsNone(st_after_c.get("active_protocol_amendment"))
        acc_1_id = st_after_c["pending_acceptance"]
        acc_1_pkt = json.loads((self.repo / st_after_c["requests"][acc_1_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertNotIn("protocol_amendment", acc_1_pkt)

        # R2-SF3 check: ops_recover(accept_only / preserve_batch) MUST reject BOTH unsynced legacy_alias_upgrades
        # AND an unverified on-disk reply.json for the harvest-reconciled z02 slot!
        self.host.tick(spawn=self.spawn)
        acc_1_mid = self.spawned[-1]
        bs_sf3 = self.host._state()
        bs_sf3["jobs"][acc_1_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs_sf3["by_request_key"][acc_1_id].update(status="reconcile_needed", verdict="BLOCKED")
        extra_up = [{"previous_actual_gpuh": round(18.0 / 3600.0, 6), "previous_cpu_seconds": 16.0,
                     "new_actual_gpuh": round(18.0 / 3600.0, 6), "new_cpu_seconds": 16.0,
                     "delta_gpuh": 0.0, "delta_cpu_seconds": 0.0, "tasks_delta": [], "note": "unsynced", "at": "2026-12-26T00:00:00Z"}]
        bs_sf3["by_request_key"][z02_id]["reconciled_harvest"]["legacy_alias_upgrades"] = extra_up
        bs_sf3["jobs"][z02_mid]["reconciled_harvest"]["legacy_alias_upgrades"] = extra_up
        self.save(self.state_path, bs_sf3)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{acc_1_id}: Transient read-only accept stall",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "does not match|unsynced Bridge legacy_alias_upgrades"):
                self.ctrl.ops_recover(self.topic, self.due, "must catch unsynced harvest in preserve_batch")
        # Restore z02 proof on Bridge without extra_up, then plant an unverified reply.json on z02 to prove _verify_host_harvest_replies_for_slot runs in preserve_batch!
        bs_sf3["by_request_key"][z02_id]["reconciled_harvest"].pop("legacy_alias_upgrades")
        bs_sf3["jobs"][z02_mid]["reconciled_harvest"].pop("legacy_alias_upgrades")
        self.save(self.state_path, bs_sf3)
        z02_par_rp = (self.repo / st_after_c["requests"][z02_id]["request"]).with_name("reply.json")
        z02_par_rp.write_text(json.dumps({"id": z02_id, "verdict": "OK", "gpuh": 0.01}), encoding="utf-8")
        try:
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "attempt already produced a reply\\.json"):
                    self.ctrl.ops_recover(self.topic, self.due, "must verify host harvest replies in preserve_batch")
        finally:
            z02_par_rp.unlink(missing_ok=True)
        # R2-M2 check: Simulate pending_acceptance acc_1 returning status='done' BLOCKED -> scientific review (NOT reconcile_needed)!
        bs_sf3["jobs"][acc_1_mid].update(status="done", verdict="BLOCKED", rc=0)
        bs_sf3["by_request_key"][acc_1_id].update(status="done", verdict="BLOCKED")
        self.save(self.state_path, bs_sf3)
        res_path.unlink(missing_ok=True)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{acc_1_id}: acceptance verdict BLOCKED / path error",
            review_kind=general_local.REVIEW_KIND_SCIENTIFIC,
        )
        # Replay of ap_clear MUST be rejected by R2-M3 replay guard!
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "already been consumed"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_clear, close_unstarted_to_accept=True)
        # Fresh approval bound to current result_sha256: FIRST verify R3-P2-1 rejects active 'retry' status and live pid!
        res_sha_m2 = hashlib.sha256(res_path.read_bytes()).hexdigest()
        ap_m2 = write_ap("m2_retry_acc.json", dict(
            base_ap, result_sha256=res_sha_m2, close_unstarted_to_accept=True,
            protocol_amendment="Plan A retry acceptance",
        ))
        bs_retry_acc = copy.deepcopy(bs_sf3)
        bs_retry_acc["by_request_key"][acc_1_id]["status"] = "retry"
        self.save(self.state_path, bs_retry_acc)
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "still running|cannot replace active pending_acceptance"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_m2, close_unstarted_to_accept=True)
        bs_pid_acc = copy.deepcopy(bs_sf3)
        bs_pid_acc["jobs"][acc_1_mid]["pid"] = 99999
        self.save(self.state_path, bs_pid_acc)
        with mock.patch.dict(os.environ, dir_env):
            with self.assertRaisesRegex(ValueError, "still running|cannot replace active pending_acceptance"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_m2, close_unstarted_to_accept=True)
        self.save(self.state_path, bs_sf3)
        # Clean done/BLOCKED pending_acceptance unlocks deadlock (R2-M2)!
        with mock.patch.dict(os.environ, dir_env):
            r_m2 = self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_m2, close_unstarted_to_accept=True)
        self.assertEqual(r_m2["mode"], "close_unstarted_to_accept")
        st_m2 = general_local.read_state(area)
        self.assertTrue(st_m2["requests"][acc_1_id].get("reopened_replaced"))
        acc_2_id = st_m2["pending_acceptance"]
        self.assertNotEqual(acc_2_id, acc_1_id)

        # Also test follow-on ops_recover(accept_only) before completing accept with kind='auxiliary' (R2-M1 full chain!)
        self.host.tick(spawn=self.spawn)
        acc_2_mid = self.spawned[-1]
        bs_ac2 = self.host._state()
        bs_ac2["jobs"][acc_2_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs_ac2["by_request_key"][acc_2_id].update(status="reconcile_needed", verdict="BLOCKED")
        self.save(self.state_path, bs_ac2)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{acc_2_id}: transient accept stall before auxiliary verdict",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            r_ac_ops = self.ctrl.ops_recover(self.topic, self.due, "recover accept_only")
        self.assertEqual(r_ac_ops["mode"], "accept_only")

        # Complete accept with versions=[{"kind": "auxiliary", ...}] + continuation="continue" -> advance() MUST auto-plan (R2-M1 / R3-P1-1)!
        orig_save = self.save

        def aux_save(path, payload):
            if str(path).endswith("last_message.txt") and isinstance(payload, dict):
                gen_p = payload.get("general")
                closeout_p = gen_p.get("closeout") if isinstance(gen_p, dict) else None
                if isinstance(closeout_p, dict) and isinstance(closeout_p.get("versions"), list):
                    payload = copy.deepcopy(payload)
                    for v in payload["general"]["closeout"]["versions"]:
                        v["kind"] = "auxiliary"
                        v["endpoint"] = None
                    acc_paths = (payload["general"].get("acceptance") or {}).get("paths")
                    if isinstance(acc_paths, dict):
                        for p_obj in acc_paths.values():
                            if isinstance(p_obj, dict):
                                p_obj["impact"] = "not_run"
            return orig_save(path, payload)

        self.host.tick(spawn=self.spawn)
        with mock.patch.object(self, "save", side_effect=aux_save):
            self.model(decision="continue")
        self.host.tick(spawn=self.spawn)
        st_m1 = general_local.read_state(area)
        self.assertIsNone(st_m1["batch"])
        self.assertEqual(len(st_m1["history"]), 1)
        self.assertEqual(st_m1["history"][-1]["closeout"]["versions"][0]["kind"], "auxiliary")
        self.assertFalse(general_local._batch_has_verified_science(st_m1["history"][-1], controller=self.ctrl, area=area))
        self.assertTrue(general_local._is_manager_closed_to_accept_handoff(st_m1, st_m1["history"][-1]["event"]))
        self.assertTrue(st_m1["pending_plan"], "advance() MUST auto-plan after manager close_unstarted_to_accept + accept_only + auxiliary verdict!")
        self.assertFalse(res_path.exists())

        # R2-M1 part 2 / R3-SF1: can_retry_engineering MUST return True (without KeyError or swallowing exceptions)
        # when a pure engineering batch contains a closed unstarted slot with no 'request' key!
        st_eng_chk = copy.deepcopy(st_m1)
        st_eng_chk["local_reopens"] = []
        st_eng_chk["history"][-1]["items"]["reconcile"]["outcome"] = "infrastructure"
        st_eng_chk["history"][-1]["items"]["reconcile"]["cost"] = {"gpu_hours": 0.0, "cpu_seconds": 3.0}
        st_eng_chk["history"][-1]["items"]["z02"]["cost"] = {"gpu_hours": 0.005, "cpu_seconds": 16.0}
        # z03 has status='not_run', outcome='not_run', and NO 'request' key -> must NOT raise KeyError and MUST return True!
        self.assertNotIn("request", st_eng_chk["history"][-1]["items"]["z03"])
        self.assertTrue(general_local.can_retry_engineering(self.ctrl, st_eng_chk))

        # R3-M1 part 2 (unmodified st_m1): appending a fresh 0.01 GPUh infrastructure batch ev2 after manager-adjudicated
        # auxiliary batch ev1 MUST NOT penetrate into ev1's completed slot; can_retry_engineering MUST return True!
        st_ev2_chk = copy.deepcopy(st_m1)
        ev2_entry = copy.deepcopy(st_ev2_chk["history"][-1])
        ev2_entry["event"] = "NV77-03-v2-r3m1ev2000000001"
        ev2_entry["items"] = {
            "ev2_probe": {
                "status": "not_run",
                "outcome": "infrastructure",
                "cost": {"gpu_hours": 0.0, "cpu_seconds": 5.0},
                "contract": {"budget": {"gpu_hours": 0.15, "cpu_seconds": 20}},
            }
        }
        st_ev2_chk["history"].append(ev2_entry)
        self.assertEqual(st_ev2_chk["history"][0]["items"]["reconcile"]["outcome"], "completed")
        self.assertTrue(general_local.can_retry_engineering(self.ctrl, st_ev2_chk))

        # R3-M1 part 1 (unmodified st_m1): transient stall on pending_plan -> ops_recover(mode='replan') ->
        # MUST STILL allow signing the 0.25 GPUh (> 0.15 cap) Plan A batch without circuit-breaker false positive!
        plan_1_id = st_m1["pending_plan"]
        plan_1_mid = self.spawned[-1]
        bs_p1 = self.host._state()
        bs_p1["jobs"][plan_1_mid].update(status="reconcile_needed", verdict="BLOCKED", rc=-10, pid=None, worker_pid=None)
        bs_p1["by_request_key"][plan_1_id].update(status="reconcile_needed", verdict="BLOCKED")
        self.save(self.state_path, bs_p1)
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{plan_1_id}: transient read-only plan stall after auxiliary accept",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        with mock.patch.dict(os.environ, mon_env):
            r_p1_ops = self.ctrl.ops_recover(self.topic, self.due, "recover pending_plan after close_unstarted_to_accept")
        self.assertEqual(r_p1_ops["mode"], "replan")
        self.host.tick(spawn=self.spawn)

        # R2-M4 real archive + R3-M1/R3-P1-2 sign() (> 0.15 GPUh Plan A budget MUST NOT trip engineering circuit-breaker!):
        # Sign the newly armed plan (0.25 GPUh > 0.15 cap!) -> start it -> Bridge settles & upgrades -> REAL reopen_handoff -> 2x sync!
        def one_item_plan_m4(packet):
            ans = orig_plan_answer(packet)
            base_task = dict(ans["plan"]["tasks"][0])
            base_exec = dict(ans["execution"]["reconcile"])
            ans["plan"]["tasks"] = [dict(base_task, id="reconcile")]
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.25, "cpu_seconds": 20})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=one_item_plan_m4):
            self.model()  # sign new plan -> arms execution

        m4_mid = self.spawned[-1]
        bs_m4 = self.host._state()
        m4_id = bs_m4["jobs"][m4_mid]["contract"]["id"]
        m4_att = bs_m4["jobs"][m4_mid]["attempt_id"]
        m4_cl = self.ctrl.start(self.topic, m4_id, m4_att)
        m4_rel = f"{m4_cl['workdir']}/m4_alias.json"
        (self.repo / m4_rel).parent.mkdir(parents=True, exist_ok=True)
        # Write harvest JSON with wall_s=18.0 (alias) so pre-upgrade R7 settled at 9s, then upgrade to 18s!
        m4_raw = json.dumps({"request": m4_id, "status": "infrastructure", "wall_s": 18.0, "cpu_s": 16.0}).encode("utf-8")
        (self.repo / m4_rel).write_bytes(m4_raw)
        m4_sha = hashlib.sha256(m4_raw).hexdigest()
        g9 = round(9.0 / 3600.0, 6)
        q_m4 = {
            "id": "TR3M4", "topic": self.topic, "status": "done", "node": "l40s-1",
            "reconcile_needed": False, "harvest_reconciled": True, "argv_task": m4_id,
            "rc": 0, "attempts": 1, "argv": ["--task", m4_id, "--local-json", m4_rel],
            "actual_gpuh": g9, "result_sha256": m4_sha,
            "attempt_records": [{"attempt": 1, "wall_s": 9.0, "rc": 0}],
            "codex_general": {"topic": self.topic, "request": m4_id, "attempt": m4_att},
        }
        old_tasks = json.loads((self.state_path.parent / "gpu_tasks.json").read_text(encoding="utf-8"))["tasks"]
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 10, "tasks": old_tasks + [q_m4]}), encoding="utf-8"
        )
        m4_leg_proof = {
            "schema_version": 1, "mode": "infrastructure", "request": m4_id,
            "task_ids": ["TR3M4"], "harvest_sha256": m4_sha,
            "harvest_sha256_by_task": {"TR3M4": m4_sha},
            "harvest_status": "infrastructure", "billed_seconds": 9.0,
            "cpu_seconds": 9.0, "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": g9,
            "tasks": [{
                "task_id": "TR3M4", "harvest_path": m4_rel, "harvest_sha256": m4_sha,
                "harvest_status": "infrastructure", "billed_seconds": 9.0,
                "cpu_seconds": 9.0, "cpu_seconds_source": "wall_clock_fallback", "actual_gpuh": g9,
            }],
        }
        bs_m4["jobs"][m4_mid].update(status="done", verdict="OK", rc=0, actual_gpuh=g9, pid=None, worker_pid=None,
                                     reconciled_harvest=copy.deepcopy(m4_leg_proof))
        bs_m4["by_request_key"][m4_id].update(status="done", verdict="OK", actual_gpuh=g9,
                                              reconciled_harvest=copy.deepcopy(m4_leg_proof))
        self.save(self.state_path, bs_m4)

        # Bridge upgrades FIRST (writes legacy_alias_upgrades=[U1], actual_gpuh 0.0025 -> 0.0050)!
        up_m4 = self.host.reconcile_harvest_actual_cost(
            m4_id, self.repo, apply=True, science=False, upgrade_legacy_aliases=True, note="m4-upgrade-first"
        )
        self.assertEqual(len(up_m4["proof"]["legacy_alias_upgrades"]), 1)

        # Now REAL reopen_handoff archives the started batch directly (writing reconciled_actual_costs with legacy_alias_upgrades)!
        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{m4_id}: host-verified infrastructure harvest settled",
            review_kind=general_local.REVIEW_KIND_SCIENTIFIC,
        )
        res_sha_m4 = hashlib.sha256(res_path.read_bytes()).hexdigest()
        ap_m4 = write_ap("m4_real_archive.json", dict(
            base_ap, result_sha256=res_sha_m4,
        ))
        with mock.patch.dict(os.environ, dir_env):
            self.ctrl.reopen_handoff(self.topic, self.research, self.due, ap_m4)
        st_m4_arch = general_local.read_state(area)
        rb_m4 = st_m4_arch["reopened_batches"][-1]
        self.assertTrue(rb_m4["reconciled_actual_costs"][m4_id].get("legacy_alias_upgrades"))
        self.assertIsNone(rb_m4["batch"]["items"]["reconcile"].get("reconciled_harvest"))

        # Call sync_harvest_upgrade TWICE: 1st backfills archived slot proof/cost with 0 delta; 2nd returns idempotent=True!
        with mock.patch.dict(os.environ, mon_env):
            sy_m4_1 = self.ctrl.sync_harvest_upgrade(self.topic, m4_id)
            self.assertFalse(sy_m4_1["idempotent"])
            self.assertEqual(sy_m4_1["delta_gpuh"], 0.0)
            self.assertEqual(sy_m4_1["delta_cpu_seconds"], 0.0)
            sy_m4_2 = self.ctrl.sync_harvest_upgrade(self.topic, m4_id)
            self.assertTrue(sy_m4_2["idempotent"])


if __name__ == "__main__":
    unittest.main()
