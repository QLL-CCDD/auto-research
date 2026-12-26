"""Adversarial regression tests for monitor-verified unsubmitted zero-GPU execution settlement."""

import copy
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import general_local
import test_general_local


_HDR_FMT = (
    "=== 2026-12-26 18:52:07 attempt {attempts} ({attempt_id}) "
    "profile=astra_high_coding model=gpt-6.3-astra effort=high sandbox=workspace-write "
    "thread_mode={thread_mode} thread_id=new reuse=disabled_or_unscoped"
)

_DISCONNECT_LOG_TEMPLATE = (
    "\n"
    + _HDR_FMT.format(attempts="{attempts}", attempt_id="{attempt_id}", thread_mode="fresh")
    + "\n"
    "Warning: -c/--config for model_reasoning_effort is deprecated. Use --effort <LEVEL>.\n"
    "2026-12-26T10:52:13.480060Z ERROR codex_models_manager::manager: failed to refresh available models: request timed out\n"
    '{{"type":"thread.started","thread_id":"01a2b1fa-b9b3-7831-b774-210b1d93e4d8"}}\n'
    '{{"type":"turn.started"}}\n'
    '{{"type":"error","message":"Reconnecting... 2/5 (workspace routing discovery failed)"}}\n'
    '{{"type":"item.completed","item":{{"id":"item_0","type":"error","message":"Falling back from WebSockets to HTTPS transport.","severity":"warning"}}}}\n'
    '{{"type":"turn.failed","error":{{"message":"workspace routing discovery failed"}}}}\n'
)


class VerifyUnsubmittedZeroGpuTests(test_general_local.LocalFlowTests):
    """End-to-end & adversarial tests for gpt_bridge_host.verify_unsubmitted_zero_gpu_request."""

    def _setup_unsubmitted_disconnect(self, *, budget_gpuh=0.6, log_override=None, rc=1):
        self.setup_local(windows_write_stagger_s=0)
        (self.state_path.parent / "gpu_tasks.json").write_text(
            json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8"
        )
        orig_plan_answer = self.plan_answer

        def paid_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": budget_gpuh, "cpu_seconds": 80})}
            return ans

        with mock.patch.object(self, "plan_answer", side_effect=paid_plan):
            self.handoff()
            self.host.tick(spawn=self.spawn)
            self.model()

        area = self.ctrl.path(self.topic)
        exec_mid = self.spawned[-1]
        bs = self.host._state()
        exec_id = bs["jobs"][exec_mid]["contract"]["id"]
        att_id = bs["jobs"][exec_mid]["attempt_id"]
        # Simulate Codex API disconnect before G start: slot stays status='requested', workdir never created, rc=1
        bs["jobs"][exec_mid].update(
            status="reconcile_needed", verdict="BLOCKED", rc=rc,
            actual_gpuh=None, pid=None, worker_pid=None, local_receipt=False,
        )
        bs["by_request_key"][exec_id].update(
            status="reconcile_needed", verdict="BLOCKED", actual_gpuh=None,
        )
        self.save(self.state_path, bs)

        req_p = Path(bs["jobs"][exec_mid]["request"])
        att_dir = req_p.parent / "attempts" / att_id
        att_dir.mkdir(parents=True, exist_ok=True)
        (att_dir / "last_message.txt").write_text("", encoding="utf-8")
        (att_dir / "progress.json").write_text(json.dumps({"phase": "exited", "elapsed_s": 170.8}), encoding="utf-8")

        log_dir = self.queue / self.host.LOGS
        log_dir.mkdir(parents=True, exist_ok=True)
        log_p = log_dir / f"{exec_mid}.log"
        log_text = (
            log_override
            if log_override is not None
            else _DISCONNECT_LOG_TEMPLATE.format(attempts=1, attempt_id=att_id)
        )
        log_p.write_text(log_text, encoding="utf-8")

        general_local.publish_result(
            self.ctrl, area, general_local.read_state(area), "review",
            f"{exec_id}: Original local attempt exited without a verified reply (rc={rc})",
            review_kind=general_local.REVIEW_KIND_ENGINEERING,
        )
        mon_cid = "mon-cid-unsubmitted"
        (self.queue / "repo_manager_id.txt").write_text(mon_cid, encoding="utf-8")
        mon_env = {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": mon_cid}
        return area, exec_id, exec_mid, att_id, log_p, mon_env

    def test_nv505_end_to_end_verify_and_ops_recover_preserves_full_scientific_budget(self):
        """Mirror NV505-11: monitor verify-unsubmitted-zero-gpu -> ops-recover --zero-side-effect-verified -> sign 0.6 GPUh (>0.15 cap) plan."""
        area, exec_id, exec_mid, att_id, log_p, mon_env = self._setup_unsubmitted_disconnect(budget_gpuh=0.6)

        # 1) Before verification, ops-recover --zero-side-effect-verified MUST refuse (no zero-cost proof)
        with mock.patch.dict(os.environ, mon_env):
            with self.assertRaisesRegex(ValueError, "unknown actual_gpuh and no zero-cost proof"):
                self.ctrl.ops_recover(self.topic, self.due, "recover disconnect", zero_side_effect_verified=True)

        # 2) Unauthorized caller MUST be rejected on --apply
        with mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore", "ANTIGRAVITY_CONVERSATION_ID": "wrong-lane"}, clear=False):
            with self.assertRaisesRegex(ValueError, "restricted to the deployed repo monitor"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=True)
        with mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "survey", "ANTIGRAVITY_CONVERSATION_ID": "mon-cid-unsubmitted"}, clear=False):
            with self.assertRaisesRegex(ValueError, "AUTO_RESEARCH_MODE=explore"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=True)

        # 3) Dry-run succeeds read-only without mutating Bridge state
        dry = self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False, note="dry check")
        self.assertFalse(dry["applied"])
        self.assertFalse(dry["already_verified"])
        self.assertEqual(dry["proof"]["slot_item"], "reconcile")
        self.assertIsNone(self.host._state()["by_request_key"][exec_id]["actual_gpuh"])

        # 4) Monitor --apply writes proof & actual_gpuh=0.0 while keeping status='reconcile_needed'
        with mock.patch.dict(os.environ, mon_env):
            res = self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=True, note="Codex API disconnect")
        self.assertTrue(res["applied"])
        self.assertFalse(res["already_verified"])
        bs_after = self.host._state()
        self.assertEqual(bs_after["by_request_key"][exec_id]["status"], "reconcile_needed")
        self.assertEqual(bs_after["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertTrue(bs_after["by_request_key"][exec_id]["monitor_verified_unsubmitted_zero_gpu"])
        self.assertTrue(bs_after["jobs"][exec_mid]["monitor_verified_unsubmitted_zero_gpu"])

        # 5) Re-applying is strictly idempotent
        with mock.patch.dict(os.environ, mon_env):
            res2 = self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=True, note="Codex API disconnect")
        self.assertFalse(res2["applied"])
        self.assertTrue(res2["already_verified"])

        # 6) ops-recover --zero-side-effect-verified succeeds atomically (both precheck & post-state-commit!)
        with mock.patch.dict(os.environ, mon_env):
            rec = self.ctrl.ops_recover(self.topic, self.due, "recover unsubmitted disconnect", zero_side_effect_verified=True)
        self.assertEqual(rec["mode"], "replan")
        bs_done = self.host._state()
        self.assertEqual(bs_done["by_request_key"][exec_id]["status"], "done")
        self.assertEqual(bs_done["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertTrue(bs_done["by_request_key"][exec_id]["zero_side_effect_archived"])
        st_next = general_local.read_state(area)
        self.assertEqual(st_next["spent"]["gpu_hours"], 0.0)
        self.assertTrue(st_next["pending_plan"])

        # 7) Newly armed plan can still sign full 0.6 GPUh scientific plan (NOT blocked by 0.15 GPUh eng cap!)
        orig_plan_answer = self.plan_answer

        def full_plan(packet):
            ans = orig_plan_answer(packet)
            base_exec = dict(ans["execution"]["reconcile"])
            ans["execution"] = {"reconcile": dict(base_exec, budget={"gpu_hours": 0.6, "cpu_seconds": 80})}
            return ans

        self.host.tick(spawn=self.spawn)
        with mock.patch.object(self, "plan_answer", side_effect=full_plan):
            self.model()
        st_signed = general_local.read_state(area)
        self.assertIsNotNone(st_signed["batch"])
        self.assertEqual(st_signed["batch"]["items"]["reconcile"]["contract"]["budget"]["gpu_hours"], 0.6)

    def test_adversarial_rejections_and_toctou_protection(self):
        """Reject every tampered, started, non-empty-workdir, tool-executed, multi-attempt, unattributed-GPU, or forged case."""
        area, exec_id, exec_mid, att_id, log_p, mon_env = self._setup_unsubmitted_disconnect(budget_gpuh=0.6)
        bs_clean = self.host._state()
        st_clean = general_local.read_state(area)
        workdir_p = self.repo / st_clean["batch"]["items"]["reconcile"]["workdir"]
        orig_log = log_p.read_text(encoding="utf-8")

        # A) Isolated workdir exists (even empty!) -> MUST reject
        workdir_p.mkdir(parents=True, exist_ok=True)
        try:
            with self.assertRaisesRegex(ValueError, "isolated_workdir already exists"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        finally:
            workdir_p.rmdir()

        # B) Slot already started -> MUST reject
        st_started = copy.deepcopy(st_clean)
        st_started["batch"]["items"]["reconcile"]["status"] = "started"
        st_started["batch"]["items"]["reconcile"]["attempt"] = att_id
        (area / "state.json").write_text(json.dumps(st_started, indent=2), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not an unclaimed requested slot"):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        (area / "state.json").write_text(json.dumps(st_clean, indent=2), encoding="utf-8")

        # C) Log adversarial bypasses (P0-1): command_execution, file_change, agent_message, turn.completed,
        # stderr/stdout interleaved JSON, header tail injection, pre-header residue, open turn without turn.failed, truncated tail!
        hdr1 = _HDR_FMT.format(attempts=1, attempt_id=att_id, thread_mode="fresh")
        for bad_log in (
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"item.started","item":{{"id":"item_1","type":"command_execution","command":"ls"}}}}\n{{"type":"turn.failed"}}\n',
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"item.completed","item":{{"id":"item_1","type":"file_change","changes":[]}}}}\n{{"type":"turn.failed"}}\n',
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"item.completed","item":{{"id":"item_1","type":"agent_message","text":"hi"}}}}\n{{"type":"turn.failed"}}\n',
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"turn.completed","usage":{{"input_tokens":10}}}}\n{{"type":"turn.failed"}}\n',
            f'{hdr1}\nWARN stderr {{"type":"item.completed","item":{{"id":"i1","type":"local_shell_call"}}}}\n',
            f'{hdr1} {{"type":"item.completed","item":{{"id":"i1","type":"command_execution"}}}}\n',
            f'{{"type":"item.started","item":{{"id":"i0","type":"command_execution"}}}}\n{hdr1}\n{{"type":"turn.started"}}\n{{"type":"turn.failed"}}\n',
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"turn.failed"}}\n{{"type":"turn.started"}}\n',
            f'{hdr1}\n{{"type":"turn.started"}}\n{{"type":"turn.failed"}}',  # missing trailing newline
        ):
            log_p.write_text(bad_log, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Bridge log|Bridge attempt log"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)

        # D) Multi-attempt log: (1) attempt 1 ran command_execution, (2) attempt 1 had open turn without turn.failed -> BOTH MUST reject!
        att2 = "a2_deadbeef"
        hdr2 = _HDR_FMT.format(attempts=2, attempt_id=att2, thread_mode="fresh")
        bs_a2 = copy.deepcopy(bs_clean)
        bs_a2["jobs"][exec_mid].update(attempts=2, attempt_id=att2)
        bs_a2["by_request_key"][exec_id].update(attempt_id=att2)
        self.save(self.state_path, bs_a2)
        log_p.write_text(
            f'{hdr1}\n{{"type":"turn.started"}}\n'
            f'{{"type":"item.started","item":{{"id":"item_1","type":"command_execution","command":"python run.py"}}}}\n'
            f'{{"type":"turn.failed"}}\n{hdr2}\n{{"type":"turn.started"}}\n{{"type":"turn.failed"}}\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "tool/output item"):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        log_p.write_text(
            f'{hdr1}\n{{"type":"turn.started"}}\n'
            f'{hdr2}\n{{"type":"turn.started"}}\n{{"type":"turn.failed"}}\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "open turn"):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        self.save(self.state_path, bs_clean)
        log_p.write_text(orig_log, encoding="utf-8")

        # E) Execution traces (P1-3): non-empty last_message, start.json, nested interrupted-1/reply.json,
        # gpu-submission.json, progress_events>=2, timeout rc=-9/-10 -> ALL MUST reject!
        req_p = Path(bs_clean["jobs"][exec_mid]["request"])
        att_dir = req_p.parent / "attempts" / att_id
        lm_p = att_dir / "last_message.txt"
        lm_p.write_text("partial agent text", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-empty last_message.txt"):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        lm_p.write_text("", encoding="utf-8")

        start_p = req_p.parent / "start.json"
        start_p.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "start.json"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        finally:
            start_p.unlink(missing_ok=True)

        intr_dir = att_dir / "interrupted-1"
        intr_dir.mkdir(parents=True, exist_ok=True)
        (intr_dir / "reply.json").write_text("{}", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "execution artifact"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        finally:
            (intr_dir / "reply.json").unlink(missing_ok=True)
            intr_dir.rmdir()

        gsub_p = att_dir / "gpu-submission.json"
        gsub_p.write_text("{}", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "execution artifact"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        finally:
            gsub_p.unlink(missing_ok=True)

        prog_p = att_dir / "progress.json"
        prog_p.write_text(json.dumps({"phase": "exited", "progress_events": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "progress_events"):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        prog_p.write_text(json.dumps({"phase": "exited", "progress_events": 1}), encoding="utf-8")

        for bad_rc in (-9, -10, -11, 0):
            bs_rc = copy.deepcopy(bs_clean)
            bs_rc["jobs"][exec_mid]["rc"] = bad_rc
            self.save(self.state_path, bs_rc)
            with self.assertRaisesRegex(ValueError, "non-zero non-timeout exit code"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        self.save(self.state_path, bs_clean)

        # F) GPU queue hardening (P0-2): reject unattributed task, note-only cover with plan rk, forged non-existent std_rk_pat,
        # active/running same-topic task; ALLOW terminal task bound to a REAL registered historical execution rk!
        qpath = self.state_path.parent / "gpu_tasks.json"
        plan_rk = next(k for k, v in st_clean["requests"].items() if v.get("role") == "plan")
        for bad_task, err_re in (
            ({"id": "T999", "topic": self.topic, "status": "running", "argv": ["--dir", "x"]}, "active or reconcile_needed"),
            ({"id": "T997", "topic": self.topic, "status": "done", "note": f"covers {plan_rk}", "argv": ["--dir", "x"]}, "unattributed task"),
            ({"id": "T996", "topic": self.topic, "status": "done", "argv_task": "NV999-99-general-execution-9999-deadbeef00"}, "unattributed task"),
            ({"id": "T995", "topic": "OTHER-01", "status": "done", "codex_general": {"attempt": att_id}}, "already records task"),
        ):
            qpath.write_text(json.dumps({"version": 1, "next": 2, "tasks": [bad_task]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, err_re):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)

        # Register a REAL prior execution key in Bridge by_request_key -> terminal task bound to it MUST be allowed!
        real_other_rk = f"{self.topic}-general-execution-0001-abcdef1234"
        bs_with_prior = copy.deepcopy(bs_clean)
        bs_with_prior["by_request_key"][real_other_rk] = {
            "primary_mail": f"local-{real_other_rk}", "topic": self.topic, "kind": "branch_run", "status": "done",
        }
        self.save(self.state_path, bs_with_prior)
        qpath.write_text(json.dumps({"version": 1, "next": 2, "tasks": [
            {"id": "T998", "topic": self.topic, "status": "done", "argv_task": real_other_rk,
             "codex_general": {"topic": self.topic, "request": real_other_rk},
             "argv": ["--task", real_other_rk]},
        ]}), encoding="utf-8")
        dry_other = self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)
        self.assertEqual(dry_other["proof"]["request"], exec_id)
        self.save(self.state_path, bs_clean)
        qpath.write_text(json.dumps({"version": 1, "next": 1, "tasks": []}), encoding="utf-8")

        # G) Lock timeout fail-closed (P1-1): _lock returning False MUST raise RuntimeError!
        from contextlib import contextmanager

        @contextmanager
        def fake_timeout_lock(*_a, **_kw):
            yield False

        with mock.patch.object(self.host, "_lock", side_effect=fake_timeout_lock):
            with self.assertRaisesRegex(RuntimeError, "GPUQ_LOCK_TIMEOUT"):
                self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=False)

        # H) Hand-forged monitor_verified_unsubmitted_zero_gpu without valid proof -> precheck MUST reject!
        bs_forged = copy.deepcopy(bs_clean)
        bs_forged["by_request_key"][exec_id].update(monitor_verified_unsubmitted_zero_gpu=True, actual_gpuh=0.0)
        bs_forged["jobs"][exec_mid].update(monitor_verified_unsubmitted_zero_gpu=True, actual_gpuh=0.0)
        self.save(self.state_path, bs_forged)
        with self.assertRaisesRegex(ValueError, "unknown actual_gpuh and no zero-cost proof"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        self.save(self.state_path, bs_clean)

        # I) TOCTOU protection: valid --apply followed by workdir creation before ops-recover -> MUST reject!
        with mock.patch.dict(os.environ, mon_env):
            self.host.verify_unsubmitted_zero_gpu_request(exec_id, self.repo, apply=True)
        workdir_p.mkdir(parents=True, exist_ok=True)
        try:
            with mock.patch.dict(os.environ, mon_env):
                with self.assertRaisesRegex(ValueError, "unknown actual_gpuh and no zero-cost proof"):
                    self.ctrl.ops_recover(self.topic, self.due, "toctou test", zero_side_effect_verified=True)
        finally:
            workdir_p.rmdir()

    def test_early_cli_crash_before_turn_started_and_cli_entrypoint(self):
        """Allow prelaunch_retry pair + CLI crash before turn.started (rc=1, zero events) and test main() CLI subcommand."""
        _, exec_id, _, att_id, log_p, mon_env = self._setup_unsubmitted_disconnect(budget_gpuh=0.6, log_override="placeholder")
        h1 = _HDR_FMT.format(attempts=1, attempt_id=att_id, thread_mode="fresh")
        h2 = _HDR_FMT.format(attempts=1, attempt_id=att_id, thread_mode="fresh_prelaunch_retry")
        early_log = (
            f"\n{h1}\n"
            "Error: transient process creation failure\n"
            f"\n{h2}\n"
            "Error: fatal TLS handshake failure before thread start\n"
        )
        log_p.write_text(early_log, encoding="utf-8")

        with mock.patch.dict(os.environ, mon_env):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_dry = self.host.main(["verify-unsubmitted-zero-gpu", "--request", exec_id, "--dry-run"])
            self.assertEqual(rc_dry, 0)
            out_dry = json.loads(buf.getvalue())
            self.assertFalse(out_dry["applied"])
            self.assertTrue(out_dry["monitor_authorized"])

            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc_app = self.host.main([
                    "verify-unsubmitted-zero-gpu", "--request", exec_id,
                    "--note", "early TLS crash", "--apply",
                ])
            self.assertEqual(rc_app, 0)
            out_app = json.loads(buf2.getvalue())
            self.assertTrue(out_app["applied"])


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name in (
        "test_nv505_end_to_end_verify_and_ops_recover_preserves_full_scientific_budget",
        "test_adversarial_rejections_and_toctou_protection",
        "test_early_cli_crash_before_turn_started_and_cli_entrypoint",
    ):
        suite.addTest(VerifyUnsubmittedZeroGpuTests(name))
    return suite


if __name__ == "__main__":
    unittest.main()
