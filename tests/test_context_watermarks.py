"""Unit tests for shared role-based context watermarks & zero-gap rotation."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
OQ_DIR = REPO_ROOT / "scripts" / "offline_queue"
if str(OQ_DIR) not in sys.path:
    sys.path.insert(0, str(OQ_DIR))

import auto_monitor_daemon  # noqa: E402
import context_watermarks as cw  # noqa: E402


def _write_transcript(brain_dir: Path, cid: str, input_tok: int, cache_tok: int) -> None:
    log_dir = brain_dir / cid / ".system_generated" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"usage": {"input_tokens": input_tok, "cache_read_tokens": cache_tok}})
    (log_dir / "transcript.jsonl").write_text(line + "\n", encoding="utf-8")


class ContextWatermarksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.qdir = self.root / "queue"
        self.bdir = self.root / "brain"
        self.qdir.mkdir(parents=True)
        self.bdir.mkdir(parents=True)

        (self.qdir / "repo_manager_id.txt").write_text("11111111-1111-1111-1111-111111111111\n", encoding="utf-8")
        (self.qdir / "pipeline_optimizer_id.txt").write_text("22222222-2222-2222-2222-222222222222\n", encoding="utf-8")
        (self.qdir / "idea_manager_im_jepawm_id.txt").write_text("33333333-3333-3333-3333-333333333333\n", encoding="utf-8")
        (self.qdir / "early_auditor_id.txt").write_text("44444444-4444-4444-4444-444444444444\n", encoding="utf-8")
        (self.qdir / "nv_lanes.json").write_text(
            json.dumps({
                "lanes": [
                    {
                        "name": "NV504",
                        "cid": "55555555-5555-5555-5555-555555555555",
                        "active": True,
                        "owner": "im-jepawm",
                        "track": "test-track",
                    }
                ]
            }),
            encoding="utf-8",
        )
        (self.qdir / "role_models.json").write_text(
            json.dumps({
                "direction": "gemini-4-neon-medium",
                "idea_manager": "gemini-4-neon-medium",
                "monitor": "gemini-4-carbon-low",
                "review": "gemini-4-neon-high",
            }),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_role_tiered_watermarks(self) -> None:
        # Direction lane at 700k is OK under 720k/820k
        cid_lane = "55555555-5555-5555-5555-555555555555"
        _write_transcript(self.bdir, cid_lane, 2_000, 698_000)
        ev_ok = cw.evaluate_cid_watermark(cid_lane, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_ok["role"], "direction")
        self.assertEqual(ev_ok["soft"], 720_000)
        self.assertEqual(ev_ok["hard"], 820_000)
        self.assertEqual(ev_ok["level"], "OK")

        # Direction lane at 735k is SOFT (non-blocking)
        _write_transcript(self.bdir, cid_lane, 5_000, 730_000)
        ev_soft = cw.evaluate_cid_watermark(cid_lane, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_soft["level"], "SOFT")
        self.assertIn("[SOFT]", ev_soft["warn"])

        # Direction lane at 825k is HARD
        _write_transcript(self.bdir, cid_lane, 5_000, 820_000)
        ev_hard = cw.evaluate_cid_watermark(cid_lane, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_hard["level"], "HARD")
        self.assertIn(">=820k", ev_hard["warn"])

        # Monitor at 605k is HARD (500k/600k)
        cid_mon = "11111111-1111-1111-1111-111111111111"
        _write_transcript(self.bdir, cid_mon, 5_000, 600_000)
        ev_mon = cw.evaluate_cid_watermark(cid_mon, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_mon["role"], "monitor")
        self.assertEqual(ev_mon["level"], "HARD")

        # Auditor at 305k is HARD (220k/300k)
        cid_aud = "44444444-4444-4444-4444-444444444444"
        _write_transcript(self.bdir, cid_aud, 5_000, 300_000)
        ev_aud = cw.evaluate_cid_watermark(cid_aud, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_aud["role"], "auditor")
        self.assertEqual(ev_aud["level"], "HARD")

        # Upgrade has auto-rotation disabled (manual rotation only)
        cid_upg = "22222222-2222-2222-2222-222222222222"
        _write_transcript(self.bdir, cid_upg, 5_000, 950_000)
        ev_upg = cw.evaluate_cid_watermark(cid_upg, qdir=self.qdir, brain_dir=self.bdir)
        self.assertEqual(ev_upg["role"], "upgrade")
        self.assertTrue(ev_upg["disabled"])
        self.assertEqual(ev_upg["level"], "OK")

    def test_rotation_idempotency_and_ready_handover(self) -> None:
        old_cid = "11111111-1111-1111-1111-111111111111"
        new_cid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

        with mock.patch.object(cw, "_create_conversation", return_value=(new_cid, "RUN_STATE_RUNNING")) as m_create, \
                mock.patch.object(cw, "_archive_conversation", return_value=True) as m_arch:
            # First call: successor has not switched binding yet -> PENDING_RECOVERY
            r1 = cw.rotate_conversation(
                role="monitor",
                target="monitor",
                from_cid=old_cid,
                handover_path="handover-monitor.md",
                wait_ready_s=0,
                qdir=self.qdir,
            )
            self.assertEqual(r1["status"], "PENDING_RECOVERY")
            self.assertEqual(r1["new_cid"], new_cid)
            self.assertEqual(m_create.call_count, 1)
            self.assertEqual(m_arch.call_count, 0)

            # Second call within stall window must NOT create a duplicate window (idempotent)
            r2 = cw.rotate_conversation(
                role="monitor",
                target="monitor",
                from_cid=old_cid,
                handover_path="handover-monitor.md",
                wait_ready_s=0,
                qdir=self.qdir,
            )
            self.assertEqual(r2["status"], "PENDING_RECOVERY")
            self.assertTrue(r2["reused"])
            self.assertEqual(m_create.call_count, 1)

            # Once successor updates repo_manager_id.txt, rotation becomes READY, clears stalls, and archives old_cid
            (self.qdir / "repo_manager_id.txt").write_text(new_cid + "\n", encoding="utf-8")
            self.assertEqual(cw.check_stalled_rotations(self.qdir, stall_s=0.0), [])
            r3 = cw.rotate_conversation(
                role="monitor",
                target="monitor",
                from_cid=old_cid,
                wait_ready_s=0,
                qdir=self.qdir,
            )
            self.assertEqual(r3["status"], "READY")
            self.assertTrue(r3.get("from_archived"))
            self.assertEqual(m_create.call_count, 1)
            m_arch.assert_any_call(old_cid, env=None)
            # Also verify non-reused READY path auto-archives old_cid
            old_cid2 = "55555555-5555-5555-5555-555555555555"
            new_cid2 = "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"
            with mock.patch.object(cw, "_create_conversation", return_value=(new_cid2, "RUN_STATE_RUNNING")), \
                    mock.patch.object(cw, "_is_successor_ready", return_value=(True, "binding_switched")):
                r4 = cw.rotate_conversation(
                    role="direction",
                    target="NV504",
                    from_cid=old_cid2,
                    wait_ready_s=0,
                    qdir=self.qdir,
                )
            self.assertEqual(r4["status"], "READY")
            self.assertTrue(r4.get("from_archived"))
            m_arch.assert_any_call(old_cid2, env=None)

            # Verify ack_ready REFUSES to archive arbitrary from_cid when no matching rotation record exists
            old_cid3 = "66666666-6666-6666-6666-666666666666"
            new_cid3 = "cccccccc-dddd-eeee-ffff-000000000000"
            (self.qdir / "early_auditor_id.txt").write_text(new_cid3 + "\n", encoding="utf-8")
            m_arch.reset_mock()
            ack_unmatched = cw.ack_ready("auditor", "auditor", old_cid3, new_cid3, qdir=self.qdir)
            self.assertFalse(ack_unmatched.get("from_archived", False))
            m_arch.assert_not_called()

            # When a matching rotation record exists (pending & not yet archived), ack_ready archives old_cid4
            old_cid4 = "77777777-7777-7777-7777-777777777777"
            new_cid4 = "dddddddd-eeee-ffff-0000-111111111111"
            with mock.patch.object(cw, "_create_conversation", return_value=(new_cid4, "RUN_STATE_RUNNING")):
                cw.rotate_conversation(
                    role="auditor",
                    target="auditor",
                    from_cid=old_cid4,
                    wait_ready_s=0,
                    qdir=self.qdir,
                )
            (self.qdir / "early_auditor_id.txt").write_text(new_cid4 + "\n", encoding="utf-8")
            ack_matched = cw.ack_ready("auditor", "auditor", old_cid4, new_cid4, qdir=self.qdir)
            self.assertTrue(ack_matched.get("from_archived"))
            m_arch.assert_any_call(old_cid4, env=None)

    def test_archive_conversation_validation_http_errors_and_monotonic_flag(self) -> None:
        valid_cid = "11111111-2222-3333-4444-555555555555"
        # Invalid UUID / missing env / non-loopback host (SSRF guard) all fail safely without network calls
        self.assertFalse(cw._archive_conversation("not-a-uuid", env={"ANTIGRAVITY_CSRF_TOKEN": "t", "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999"}))
        self.assertFalse(cw._archive_conversation(valid_cid, env={}))
        self.assertFalse(cw._archive_conversation(valid_cid, env={"ANTIGRAVITY_CSRF_TOKEN": "t", "ANTIGRAVITY_LS_ADDRESS": "192.168.1.5:9999"}))
        self.assertFalse(cw._archive_conversation(valid_cid, env={"ANTIGRAVITY_CSRF_TOKEN": "t", "ANTIGRAVITY_LS_ADDRESS": "evil.example.com:443"}))

        # HTTP 200 success path verifies exact URL, JSON body, CSRF header, and timeout
        ok_resp = mock.MagicMock(status=200)
        ok_conn = mock.MagicMock()
        ok_conn.getresponse.return_value = ok_resp
        with mock.patch("http.client.HTTPConnection", return_value=ok_conn) as m_http:
            self.assertTrue(cw._archive_conversation(
                valid_cid,
                env={"ANTIGRAVITY_CSRF_TOKEN": "tok-secret", "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:43210"},
            ))
        m_http.assert_called_once_with("127.0.0.1", 43210, timeout=5)
        ok_conn.request.assert_called_once()
        req_args, req_kwargs = ok_conn.request.call_args
        self.assertEqual(req_args[0], "POST")
        self.assertEqual(req_args[1], "/product.v1.ConversationService/UpdateConversation")
        self.assertEqual(
            json.loads(req_kwargs["body"].decode("utf-8")),
            {"conversationId": valid_cid, "annotations": {"archived": True}},
        )
        self.assertEqual(req_kwargs["headers"]["x-antigravity-csrf-token"], "tok-secret")

        # CLI ack-ready missing --cid returns exit code 2 (aligned with rotate)
        with mock.patch.dict("os.environ", {"ANTIGRAVITY_CONVERSATION_ID": ""}, clear=False):
            rc_missing = cw.main([
                "--queue-dir", str(self.qdir), "ack-ready",
                "--role", "monitor", "--target", "monitor", "--from-cid", valid_cid,
            ])
        self.assertEqual(rc_missing, 2)

        # HTTP 500 or socket error returns False cleanly
        fake_resp = mock.MagicMock(status=500)
        fake_conn = mock.MagicMock()
        fake_conn.getresponse.return_value = fake_resp
        with mock.patch("http.client.HTTPConnection", return_value=fake_conn):
            self.assertFalse(cw._archive_conversation(
                valid_cid,
                env={"ANTIGRAVITY_CSRF_TOKEN": "tok", "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:43210"},
            ))
        fake_conn.request.side_effect = OSError("refused")
        with mock.patch("http.client.HTTPConnection", return_value=fake_conn):
            self.assertFalse(cw._archive_conversation(
                valid_cid,
                env={"ANTIGRAVITY_CSRF_TOKEN": "tok", "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:43210"},
            ))

        # Monotonic flag: once from_archived=True, a subsequent failed archive attempt never resets it to False
        old_cid = "88888888-8888-8888-8888-888888888888"
        new_cid = "eeeeeeee-ffff-0000-1111-222222222222"
        with mock.patch.object(cw, "_create_conversation", return_value=(new_cid, "RUN_STATE_RUNNING")), \
                mock.patch.object(cw, "_is_successor_ready", return_value=(True, "binding_switched")), \
                mock.patch.object(cw, "_archive_conversation", return_value=True):
            r_ok = cw.rotate_conversation(role="direction", target="NV505", from_cid=old_cid, wait_ready_s=0, qdir=self.qdir)
        self.assertTrue(r_ok.get("from_archived"))
        with mock.patch.object(cw, "_archive_conversation", return_value=False):
            ack_after = cw.ack_ready("direction", "NV505", old_cid, new_cid, qdir=self.qdir)
        self.assertTrue(ack_after.get("from_archived"))

    def test_stalled_rotation_alert_and_urgent_classifier(self) -> None:
        old_cid = "55555555-5555-5555-5555-555555555555"
        new_cid = "99999999-8888-7777-6666-555555555555"
        with mock.patch.object(cw, "_create_conversation", return_value=(new_cid, "RUN_STATE_RUNNING")):
            cw.rotate_conversation(
                role="direction",
                target="NV504",
                from_cid=old_cid,
                wait_ready_s=0,
                qdir=self.qdir,
            )
        stalled = cw.check_stalled_rotations(self.qdir, stall_s=0.0)
        self.assertEqual(len(stalled), 1)
        self.assertIn("NV504", stalled[0])

        # Verify urgent alert classifier catches ROTATION_STALLED & monitor HARD, but not lane SOFT
        self.assertTrue(auto_monitor_daemon._is_urgent_alert("ROTATION_STALLED count=1 targets=NV504(...)"))
        self.assertTrue(auto_monitor_daemon._is_urgent_alert("HUB_ROTATION_RECOMMENDED targets=repo_manager(9f06622e:250k>=240k tokens [HARD])"))
        self.assertFalse(auto_monitor_daemon._is_urgent_alert("HUB_ROTATION_RECOMMENDED targets=lane:NV502(c2bc3fdc:245k>=240k tokens [SOFT])"))

    def test_takeover_prompt_prioritizes_macro_idea_and_acceptance(self) -> None:
        for role, target in (("direction", "NV504"), ("idea_manager", "im-jepawm")):
            prompt = cw._build_takeover_prompt(
                role=role,
                target=target,
                from_cid="55555555-5555-5555-5555-555555555555",
                handover_path="handover-test.md",
                qdir=self.qdir,
            )
            self.assertIn("宏观 Idea", prompt)
            self.assertIn("中稿", prompt)
            self.assertIn("局部细碎", prompt)
            if role == "direction":
                self.assertIn("ar_mail.py wait --to NV504", prompt)
                self.assertIn("严禁再挂 `gpu_queue.py wait --lane NV504`", prompt)
                self.assertIn("零机械运维铁律", prompt)
        mon_prompt = cw._build_takeover_prompt(
            role="monitor",
            target="monitor",
            from_cid="11111111-1111-1111-1111-111111111111",
            handover_path="handover-monitor.md",
            qdir=self.qdir,
        )
        self.assertIn("--bind-role monitor", mon_prompt)
        self.assertIn("06_repo_manager.md", mon_prompt)


if __name__ == "__main__":
    unittest.main()
