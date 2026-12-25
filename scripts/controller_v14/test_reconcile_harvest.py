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
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaises(ValueError):
                self.ctrl.reconcile(self.topic, exec2_id, harvest_reconciled=True)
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

        mon_cid = "mon-cid-overrun"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}

        settled = self.host.reconcile_harvest_actual_cost(exec2_id, self.directory, apply=True)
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


if __name__ == "__main__":
    unittest.main()
