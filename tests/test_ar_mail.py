"""Shared mailbox (ar_mail.py) and the runtime-neutral role/lane registration in wait_job_done.py.

Runs offline: the "GitHub" side of the remote bridge is a local bare repository.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/offline_queue"))
import ar_mail  # noqa: E402
import wait_job_done as queue  # noqa: E402


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True).stdout.decode().strip()


class MailboxTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.q = self.tmp / "q"
        self.q.mkdir()
        (self.q / "nv_lanes.json").write_text(json.dumps({"lanes": [
            {"name": "B", "cid": "codex-b", "runtime": "codex", "active": True},
            {"name": "NV9", "cid": "ag-nv9", "active": True},
            {"name": "OLD", "cid": "ag-old", "active": False}]}), encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    def test_send_inbox_ack_and_addresses(self):
        res = ar_mail.send("idea-manager", "NV9", "lead for you", "rows 3-5", ["experiments/x/notes.md"], qdir=self.q)
        self.assertEqual(res["to"], "NV9")
        rows = ar_mail.inbox("NV9", qdir=self.q)
        self.assertEqual([r["subject"] for r in rows], ["lead for you"])
        self.assertEqual(rows[0]["refs"], ["experiments/x/notes.md"])
        # roles and active lanes only: a retired lane or a typo is refused, never silently dropped
        for bad in ("OLD", "nv9", "monitr", "../x", ""):
            with self.assertRaises(ValueError):
                ar_mail.send("monitor", bad, "x", qdir=self.q)
        with self.assertRaises(ValueError):
            ar_mail.send("monitor", "B", "x", "y" * (ar_mail.MAX_BODY + 1), qdir=self.q)
        with self.assertRaises(ValueError):
            ar_mail.send("monitor", "B", "", qdir=self.q)
        self.assertEqual(ar_mail.ack("NV9", [res["id"]], "done", qdir=self.q), [res["id"]])
        self.assertEqual(ar_mail.ack("NV9", [res["id"]], qdir=self.q), [res["id"]])  # idempotent
        self.assertEqual(ar_mail.inbox("NV9", qdir=self.q), [])
        done = ar_mail.inbox("NV9", include_done=True, qdir=self.q)
        self.assertEqual(done[0]["state"], "done")
        self.assertEqual(done[0]["ack_note"], "done")
        with self.assertRaises(FileNotFoundError):
            ar_mail.ack("NV9", ["20261217T000000Z-deadbeef"], qdir=self.q)

    def test_wait_is_zero_token_and_wakes_on_mail(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ar_mail.wait("monitor", timeout=0.2, interval=0.05, qdir=self.q, sync_remote=False), 3)
        self.assertIn("MAIL_WAIT_TIMEOUT", buf.getvalue())
        ar_mail.send("auditor", "monitor", "ticket stuck", qdir=self.q)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ar_mail.wait("monitor", timeout=5, interval=0.05, qdir=self.q, sync_remote=False), 0)
        self.assertIn("subject: ticket stuck", buf.getvalue())

    def test_patrol_line_flags_mail_unread_for_an_hour(self):
        res = ar_mail.send("monitor", "B", "please rebase", qdir=self.q)
        line, alerts = ar_mail.patrol_line(qdir=self.q)
        self.assertEqual((line, alerts), ("MAIL | unread B=1", []))
        f = self.q / "mail/B/new" / f"{res['id']}.json"
        old = time.time() - 3700
        os.utime(f, (old, old))
        _, alerts = ar_mail.patrol_line(qdir=self.q)
        self.assertEqual(len(alerts), 1)
        self.assertTrue(alerts[0].startswith("MAIL_STALE B n=1"))

    def test_remote_bridge_round_trip(self):
        bare = self.tmp / "origin.git"
        git(self.tmp, "init", "-q", "--bare", str(bare))
        office = self.tmp / "office"
        g1 = self.tmp / "g1"
        for d in (office, g1):
            git(self.tmp, "init", "-q", str(d))
            git(d, "remote", "add", "origin", str(bare))
        # office -> still.fail
        res = ar_mail.send("monitor", "remote", "office table ready", "see path", ["offline-queue/x.md"],
                           qdir=self.q, repo=office)
        self.assertTrue(res["pushed"], res)
        heads = git(office, "ls-remote", "--heads", "origin")
        self.assertIn(f"refs/heads/ar-mail/up/{res['id']}", heads)
        self.assertEqual(ar_mail.inbox("remote", qdir=self.q), [])  # pushed mail leaves the outbox
        git(g1, "fetch", "-q", "origin", f"refs/heads/ar-mail/up/{res['id']}")
        up = json.loads(git(g1, "show", f"FETCH_HEAD:ar_mail/{res['id']}.json"))
        self.assertEqual((up["from"], up["subject"]), ("monitor", "office table ready"))
        # still.fail -> office: one message to a lane, one to an unknown address (lands with the monitor)
        ids = []
        for to in ("NV9", "nobody"):
            mid = ar_mail.new_id()
            ids.append(mid)
            payload = json.dumps({"id": mid, "from": "remote", "to": to, "subject": "reply " + to, "body": "ok",
                                  "reply_to": res["id"]}).encode()
            sha = ar_mail._root_commit(g1, f"ar_mail/{mid}.json", payload, "down", "2026-12-17T00:00:00Z")
            git(g1, "push", "-q", "origin", f"{sha}:refs/heads/ar-mail/down/{mid}")
        out = ar_mail.pull_remote(qdir=self.q, repo=office)
        self.assertEqual(out["errors"], [])
        self.assertEqual(sorted(out["deleted"]), sorted(ids))
        nv9 = ar_mail.inbox("NV9", qdir=self.q)
        self.assertEqual((nv9[0]["subject"], nv9[0]["origin"], nv9[0]["reply_to"]), ("reply NV9", "remote", res["id"]))
        mon = ar_mail.inbox("monitor", qdir=self.q)
        self.assertEqual(mon[0]["undeliverable_to"], "nobody")
        self.assertNotIn("ar-mail/down", git(office, "ls-remote", "--heads", "origin"))
        # a branch whose delete failed earlier is not delivered twice
        sha = ar_mail._root_commit(g1, f"ar_mail/{ids[0]}.json", b'{"to": "NV9", "subject": "dup"}', "down",
                                   "2026-12-17T00:00:01Z")
        git(g1, "push", "-q", "origin", f"{sha}:refs/heads/ar-mail/down/{ids[0]}")
        ar_mail.pull_remote(qdir=self.q, repo=office)
        self.assertEqual(len(ar_mail.inbox("NV9", qdir=self.q)), 1)
        # a commit carrying anything but its one message file is refused and left for inspection
        mid = ar_mail.new_id()
        env = dict(os.environ, GIT_INDEX_FILE=str(self.tmp / "idx"))
        for rel in (f"ar_mail/{mid}.json", "scripts/evil.py"):
            b = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=g1, input=b"{}", capture_output=True,
                               check=True).stdout.decode().strip()
            subprocess.run(["git", "update-index", "--add", "--cacheinfo", f"100644,{b},{rel}"], cwd=g1, env=env,
                           check=True)
        tree = subprocess.run(["git", "write-tree"], cwd=g1, env=env, capture_output=True, check=True).stdout.decode().strip()
        bad = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", tree, "-m", "x"],
                             cwd=g1, capture_output=True, check=True).stdout.decode().strip()
        git(g1, "push", "-q", "origin", f"{bad}:refs/heads/ar-mail/down/{mid}")
        out = ar_mail.pull_remote(qdir=self.q, repo=office)
        self.assertEqual(len(out["errors"]), 1)
        self.assertIn(f"ar-mail/down/{mid}", git(office, "ls-remote", "--heads", "origin"))
        # a push whose acknowledgement was lost (message still in the outbox) is retried as the same commit
        res2 = ar_mail.send("monitor", "remote", "retry me", qdir=self.q, repo=office, push=False)
        first = ar_mail.push_outbox(qdir=self.q, repo=office)
        self.assertEqual(first["pushed"], [res2["id"]])
        done_f = self.q / "mail/remote/done" / f"{res2['id']}.json"
        msg = json.loads(done_f.read_text(encoding="utf-8"))
        for k in ("acked_at", "ack_note", "state"):
            msg.pop(k, None)
        (self.q / "mail/remote/new" / f"{res2['id']}.json").write_text(json.dumps(msg), encoding="utf-8")
        done_f.unlink()
        again = ar_mail.push_outbox(qdir=self.q, repo=office)
        self.assertEqual((again["pushed"], again["errors"]), ([res2["id"]], []))

    def test_ack_moves_a_corrupt_message_out_of_the_inbox(self):
        box = self.q / "mail/monitor/new"
        box.mkdir(parents=True)
        mid = "20261217T000000Z-0badf00d"
        (box / f"{mid}.json").write_text("[1, 2]", encoding="utf-8")
        rows = ar_mail.inbox("monitor", qdir=self.q)
        self.assertEqual(rows[0]["corrupt"], "id mismatch or not an object")
        self.assertEqual(ar_mail.ack("monitor", [mid], qdir=self.q), [mid])
        self.assertEqual(ar_mail.inbox("monitor", qdir=self.q), [])

    def test_unreadable_lane_registry_is_not_taken_for_no_lanes(self):
        (self.q / "nv_lanes.json").write_text("{broken", encoding="utf-8")
        with self.assertRaises(ar_mail.RegistryUnreadable):
            ar_mail.check_address("NV9", qdir=self.q)
        self.assertEqual(ar_mail.check_address("monitor", qdir=self.q), "monitor")

    def test_package_import_shares_one_queue_module(self):
        sys.path.insert(0, str(ROOT))
        try:
            from scripts.offline_queue import ar_mail as pkg_mail
            from scripts.offline_queue import wait_job_done as pkg_queue
        finally:
            sys.path.remove(str(ROOT))
        self.assertIs(pkg_mail.wq, pkg_queue)

    def test_failed_push_stays_queued(self):
        res = ar_mail.send("monitor", "remote", "no network", qdir=self.q, repo=self.tmp / "missing")
        self.assertFalse(res["pushed"])
        self.assertIn("push_error", res)
        self.assertEqual(len(ar_mail.inbox("remote", qdir=self.q)), 1)


class RoleAndLaneRegistrationTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.q = Path(self._td.name)
        self.patches = [patch.object(queue, "STATE_DIR", self.q),
                        patch.object(queue, "NV_LANES_FILE", self.q / "nv_lanes.json")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self._td.cleanup()

    def run_q(self, fn, *a, **kw):
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            rc = fn(*a, **kw)
        return rc, out.getvalue() + err.getvalue()

    def test_lane_is_not_taken_across_runtimes_silently(self):
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-d03", "jepa", runtime="codex",
                                    state="/w/D03/state")[0], 0)
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-d03b", "jepa", runtime="codex")[0], 5)
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-d03b", "jepa", runtime="codex", replace="wrong")[0], 5)
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-d03b", "jepa", runtime="codex", replace="codex-d03")[0], 0)
        rc, txt = self.run_q(queue.enroll_nv_lane, "D03", "ag-window", "jepa")
        self.assertEqual(rc, 5)
        self.assertIn("LANE_HELD_BY_OTHER_RUNTIME", txt)
        rec = queue.load_lane_records()[0]
        self.assertEqual((rec["cid"], rec["runtime"]), ("codex-d03b", "codex"))
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "ag-window", "jepa", replace="codex-d03b")[0], 0)
        rec = queue.load_lane_records()[0]
        self.assertEqual((rec["cid"], rec["runtime"], rec["state"]), ("ag-window", "antigravity", ""))
        # and back to Codex only with --replace too
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-new", runtime="codex")[0], 5)
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "D03", "codex-new", runtime="codex", replace="ag-window")[0], 0)

    def test_bind_role_one_conversation_per_role_across_runtimes(self):
        self.assertEqual(self.run_q(queue.bind_role, "auditor", "ag-auditor-1")[0], 0)
        self.assertEqual((self.q / "early_auditor_id.txt").read_text(encoding="utf-8"), "ag-auditor-1")
        self.assertEqual(queue.role_runtime("auditor"), "antigravity")
        rc, txt = self.run_q(queue.bind_role, "auditor", "codex-auditor")
        self.assertEqual(rc, 5)
        self.assertIn("--replace ag-auditor-1", txt)
        self.assertEqual(self.run_q(queue.bind_role, "auditor", "codex-auditor", "codex", "ag-auditor-1")[0], 0)
        self.assertEqual(queue.role_runtime("auditor"), "codex")
        self.assertEqual(self.run_q(queue.bind_role, "controller", "codex-auditor")[0], 5)  # one role per thread
        queue.enroll_nv_lane("NV9", "ag-nv9", "x")
        self.assertEqual(self.run_q(queue.bind_role, "monitor", "ag-nv9")[0], 5)  # lanes are not reviewers
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "NV10", "codex-auditor", "x")[0], 5)  # nor the reverse
        self.assertEqual(self.run_q(queue.bind_role, "monitor", "ag-monitor")[0], 0)
        (self.q / "lead_controller_id.txt").write_text("hand-written-id", encoding="utf-8")
        self.assertEqual(queue.role_runtime("controller"), "unknown")

    def test_wait_reviews_refuses_a_hub_that_is_not_registered(self):
        (self.q / "early_auditor_id.txt").write_text("codex-auditor", encoding="utf-8")
        with patch.object(queue, "REVIEW_QUEUE_FILE", self.q / "review_queue.json"):
            rc, txt = self.run_q(queue.wait_reviews, "auditor", timeout=0.1, interval=0.05, cid="ag-auditor")
            self.assertEqual(rc, 6)
            self.assertIn("HUB_NOT_REGISTERED", txt)
            self.assertFalse((self.q / "hub_wait_auditor.json").exists())
            rc, txt = self.run_q(queue.wait_reviews, "auditor", timeout=0.1, interval=0.05, cid="codex-auditor")
            self.assertEqual(rc, 3)
            beat = json.loads((self.q / "hub_wait_auditor.json").read_text(encoding="utf-8"))
            self.assertEqual(beat["cid"], "codex-auditor")
            # without --cid the old behaviour stays (hubs deployed before this change)
            self.assertEqual(self.run_q(queue.wait_reviews, "auditor", timeout=0.1, interval=0.05)[0], 3)

    def test_patrol_accepts_a_hub_on_either_runtime_and_shows_mail(self):
        from concurrent.futures import Future
        import concurrent.futures

        class _FakePool:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def submit(self, fn, *a, **kw):
                fut = Future()
                name = getattr(fn, "__name__", "")
                if "l40s" in name:
                    fut.set_result("L40S_QUEUE (cached=True, active=1, pending=0, max_slot=P188):")
                elif "colab" in name:
                    fut.set_result("COLAB_STATUS cdp=True schedulable_idle=True")
                elif "gpumgr" in name:
                    fut.set_result("GPU ok")
                elif "health" in name:
                    fut.set_result('DASHBOARD_8768: HTTP 200 {"ok": true}\nLEDGER_SUMMARY total=1')
                elif "batches" in name:
                    fut.set_result({"states": [], "alerts": [], "gpu_work": 0})
                else:
                    fut.set_result("NUDGE_REQUIRED count=0\nUNDELIVERED_ALERT_REQUIRED count=0")
                return fut

        w = self.q / "watch"
        hub = w / "hub-auditor"
        hub.mkdir(parents=True)
        (hub / "owner.json").write_text(json.dumps({"thread_id": "codex-aud"}), encoding="utf-8")
        (hub / "status.json").write_text(json.dumps({"status": "REPLACED", "reason": "early_auditor_id.txt names ag-aud"}),
                                         encoding="utf-8")
        submitted = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 300))
        (self.q / "review_queue.json").write_text(json.dumps({"items": [
            {"idea_id": "X-1", "role": "auditor", "version": "v1", "status": "PENDING", "submitted_at": submitted}]}),
            encoding="utf-8")
        self.run_q(queue.bind_role, "auditor", "ag-aud")
        queue._hub_wait_beat("auditor", "ag-aud")
        ar_mail.send("auditor", "monitor", "please look at X-1 inputs", qdir=self.q)

        def patrol():
            buf = io.StringIO()
            with patch.object(concurrent.futures, "ThreadPoolExecutor", return_value=_FakePool()), \
                    patch.object(queue, "REVIEW_QUEUE_FILE", self.q / "review_queue.json"), \
                    patch.object(queue, "_check_hub_context_watermarks", return_value=[]), \
                    patch.object(queue, "l40s_live_counts",
                                 return_value=dict(running=1, pending=0, daemon_alive=True, daemon_pid="7")), \
                    patch.object(ar_mail, "sync", return_value={"push": {"pushed": [], "errors": []},
                                                                "pull": {"delivered": [], "deleted": [], "errors": []}}), \
                    patch.dict(os.environ, {"AUTO_RESEARCH_WATCH_DIR": str(w)}), contextlib.redirect_stdout(buf):
                self.assertEqual(queue.run_full_patrol(compact=True), 0)
            return buf.getvalue()

        with patch.object(ar_mail.wq, "STATE_DIR", self.q):
            ok = patrol()
            self.assertIn("PATROL_COMPACT_OK", ok)
            self.assertIn("MAIL | unread monitor=1", ok)
            self.assertNotIn("CODEX_REPLACED", ok)
            # the Antigravity hub stopped waiting long ago: the ticket has nobody to take it
            beat = json.loads((self.q / "hub_wait_auditor.json").read_text(encoding="utf-8"))
            beat["at"] -= 7200
            (self.q / "hub_wait_auditor.json").write_text(json.dumps(beat), encoding="utf-8")
            stale = patrol()
            self.assertNotIn("PATROL_COMPACT_OK", stale)
            self.assertIn("REVIEW_BACKLOG count=1", stale)
            # an id file nobody accounts for keeps the GPT service's REPLACED an alert
            (self.q / "role_bindings.json").unlink()
            self.assertIn("CODEX_REPLACED hub-auditor", patrol())

    def test_multi_idea_manager_addresses_and_lane_owner_compat(self):
        # Positive: existing idea_manager_*_id.txt files become independent mailbox addresses
        (self.q / "idea_manager_im_iclr_id.txt").write_text("cid-iclr-0001", encoding="utf-8")
        (self.q / "idea_manager_im_jepa_id.txt").write_text("cid-jepa-0002", encoding="utf-8")
        (self.q / "idea_manager_alpha_id.txt").write_text("cid-alpha-0003", encoding="utf-8")
        # Negative: empty file must NOT register an address
        (self.q / "idea_manager_im_empty_id.txt").write_text("   \n", encoding="utf-8")

        self.assertEqual(ar_mail.manager_names(self.q), {"im-iclr", "im-jepa", "idea-manager-alpha"})
        # Send/inbox/ack work independently; legacy idea-manager still works
        ar_mail.send("monitor", "im-iclr", "iclr ping", qdir=self.q)
        ar_mail.send("monitor", "idea-manager", "legacy ping", qdir=self.q)
        self.assertEqual(len(ar_mail.inbox("im-iclr", qdir=self.q)), 1)
        self.assertEqual(len(ar_mail.inbox("im-jepa", qdir=self.q)), 0)
        self.assertEqual(len(ar_mail.inbox("idea-manager", qdir=self.q)), 1)
        # Negative: unregistered manager raises ValueError
        with self.assertRaises(ValueError):
            ar_mail.check_address("im-unknown", self.q)

        # Compatibility: existing lane with "[im-iclr] ..." track needs NO re-enrollment; new lane supports --owner
        (self.q / "nv_lanes.json").write_text(json.dumps({"lanes": [
            {"name": "NV101", "tag": "nv101", "cid": "lane-101", "track": "[im-iclr] opt dynamics", "active": True},
            {"name": "NV999", "tag": "nv999", "cid": "lane-999", "track": "[not-a-mgr] misc", "active": True},
        ]}), encoding="utf-8")
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "NV201", "lane-201", "jepa track", owner="im-jepa")[0], 0)
        # Negative: refusing to enroll a sub-manager's own CID as a lane
        self.assertEqual(self.run_q(queue.enroll_nv_lane, "NV109", "cid-iclr-0001", "bad")[0], 5)

        owners = ar_mail.lane_owners(self.q)
        self.assertEqual(owners.get("NV101"), "im-iclr")
        self.assertEqual(owners.get("NV201"), "im-jepa")
        self.assertNotIn("NV999", owners)

    def test_hub_context_watermark_prefers_real_tokens_with_kb_fallback(self):
        brain = self.q / "brain"
        cid_ok = "cid-under-550k"
        cid_soft = "cid-soft-580k"
        cid_hard = "cid-hard-780k"
        cid_fb = "cid-fallback-kb"

        def write_tr(cid: str, lines: list[str], fname: str = "transcript.jsonl") -> Path:
            d = brain / cid / ".system_generated" / "logs"
            d.mkdir(parents=True, exist_ok=True)
            p = d / fname
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return p

        # 1) Real tokens 420k < 550k -> NO warning even if transcript_full.jsonl is > 1000 KB!
        write_tr(cid_ok, [json.dumps({"input_tokens": 2000, "cache_read_tokens": 418_000})], "transcript.jsonl")
        write_tr(cid_ok, ["x" * (1100 * 1024)], "transcript_full.jsonl")
        (self.q / "repo_manager_id.txt").write_text(cid_ok, encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q):
            self.assertEqual(queue._check_hub_context_watermarks(brain), [])

        # 2) Soft threshold (>= 550k, < 750k) -> [SOFT]
        write_tr(cid_soft, [json.dumps({"input_tokens": 3000, "cache_read_tokens": 577_000})])
        (self.q / "repo_manager_id.txt").write_text(cid_soft, encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q):
            warns = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns), 1)
            self.assertIn("580k>=550k tokens [SOFT]", warns[0])

        # 3) Hard threshold (>= 750k) -> [HARD]
        write_tr(cid_hard, [json.dumps({"input_tokens": 5000, "cache_read_tokens": 775_000})])
        (self.q / "pipeline_optimizer_id.txt").write_text(cid_hard, encoding="utf-8")
        (self.q / "repo_manager_id.txt").unlink()
        with patch.object(queue, "STATE_DIR", self.q):
            warns = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns), 1)
            self.assertIn("pipeline_optimizer", warns[0])
            self.assertIn("780k>=750k tokens [HARD]", warns[0])

        # 4) Fallback to KB ONLY when no token metadata exists: 800 KB ok, 1050 KB warns
        write_tr(cid_fb, [json.dumps({"type": "NOTE", "content": "a" * (800 * 1024)})])
        (self.q / "pipeline_optimizer_id.txt").write_text(cid_fb, encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q):
            self.assertEqual(queue._check_hub_context_watermarks(brain), [])
        write_tr(cid_fb, [json.dumps({"type": "NOTE", "content": "a" * (1050 * 1024)})])
        with patch.object(queue, "STATE_DIR", self.q):
            warns = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns), 1)
            self.assertIn(">=1000KB", warns[0])

        # 5) Nested usage.{input_tokens, cache_read_tokens} compatibility
        cid_nested = "cid-nested-usage-570k"
        write_tr(cid_nested, [json.dumps({"usage": {"input_tokens": 4000, "cache_read_tokens": 566_000}})])
        (self.q / "pipeline_optimizer_id.txt").write_text(cid_nested, encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q):
            warns = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns), 1)
            self.assertIn("570k>=550k tokens [SOFT]", warns[0])

        # 6) Dynamic scan of idea_manager*_id.txt: im-iclr, legacy single idea-manager, numbered manager,
        #    alias conflict parity with ar_mail.manager_id_map() (empty alias & lower-token different-CID alias must NOT shadow 760K),
        #    dedup by CID, UTF-8 BOM support, and rejection of invalid filenames / traversal / corrupt UTF-8
        (self.q / "pipeline_optimizer_id.txt").unlink()
        cid_im = "cid-im-iclr-760k"
        cid_im_low = "cid-im-iclr-420k"
        cid_single = "cid-single-im-560k"
        cid_num = "cid-num-im1-580k"
        write_tr(cid_im, [json.dumps({"input_tokens": 5000, "cache_read_tokens": 755_000})])
        write_tr(cid_im_low, [json.dumps({"input_tokens": 2000, "cache_read_tokens": 418_000})])
        write_tr(cid_single, [json.dumps({"input_tokens": 5000, "cache_read_tokens": 555_000})])
        write_tr(cid_num, [json.dumps({"input_tokens": 5000, "cache_read_tokens": 575_000})])
        # UTF-8 BOM on canonical manager ID file (sorts AFTER '-' so matches ar_mail.manager_id_map() last-valid-wins)
        (self.q / "idea_manager_im_iclr_id.txt").write_bytes(("\ufeff" + cid_im + "\n").encode("utf-8"))
        # Case 6a: Empty alias file idea_manager_im-iclr_id.txt must NOT shadow canonical 760K file
        (self.q / "idea_manager_im-iclr_id.txt").write_text("", encoding="utf-8")
        # Legacy single idea_manager_id.txt & numbered manager
        (self.q / "idea_manager_id.txt").write_text(cid_single, encoding="utf-8")
        (self.q / "idea_manager_1_id.txt").write_text(cid_num, encoding="utf-8")
        # Duplicate CID in another manager file -> must not emit duplicate warning
        (self.q / "idea_manager_2_id.txt").write_text(cid_num, encoding="utf-8")
        # Non-canonical filename, path traversal CID, and corrupt UTF-8 -> all safely ignored
        (self.q / "idea_managerbad_id.txt").write_text(cid_im, encoding="utf-8")
        (self.q / "idea_manager_im_evil_id.txt").write_text("..\\escape", encoding="utf-8")
        (self.q / "idea_manager_im_corrupt_id.txt").write_bytes(b"\xff\xfe" + cid_im.encode("ascii"))
        with patch.object(queue, "STATE_DIR", self.q):
            warns = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns), 3, warns)
            joined = "\n".join(warns)
            self.assertIn("im-iclr(", joined)
            self.assertIn("760k>=750k tokens [HARD]", joined)
            self.assertIn("idea-manager(", joined)
            self.assertIn("idea-manager-1(", joined)
            self.assertNotIn("idea-manager-2(", joined)
            self.assertNotIn("evil", joined)
            self.assertNotIn("corrupt", joined)
        # Case 6b: Different-CID 420K alias file idea_manager_im-iclr_id.txt must match ar_mail.manager_id_map() -> 760K wins
        (self.q / "idea_manager_im-iclr_id.txt").write_text(cid_im_low, encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q):
            warns_b = queue._check_hub_context_watermarks(brain)
            self.assertEqual(len(warns_b), 3, warns_b)
            self.assertIn("im-iclr(cid-im-i:760k>=750k tokens [HARD])", "\n".join(warns_b))

        # Case 6c: Transient PermissionError on first read of idea_manager_im_iclr_id.txt retries and still catches 760K HARD
        orig_read_text = Path.read_text
        flaky_state = {"tripped": False}
        def flaky_read_text(self_path, *a, **kw):
            if self_path.name == "idea_manager_im_iclr_id.txt" and not flaky_state["tripped"]:
                flaky_state["tripped"] = True
                raise PermissionError("transient atomic replace")
            return orig_read_text(self_path, *a, **kw)
        with patch.object(queue, "STATE_DIR", self.q), \
             patch.object(Path, "read_text", autospec=True, side_effect=flaky_read_text), \
             patch.object(queue.time, "sleep"):
            warns_c = queue._check_hub_context_watermarks(brain)
            self.assertTrue(flaky_state["tripped"])
            self.assertIn("im-iclr(cid-im-i:760k>=750k tokens [HARD])", "\n".join(warns_c))

    def test_handover_lock_prevents_late_takeover_after_abort(self):
        # 1) Role (monitor): old aborts handover under lock -> late new bind_role with --handover-file MUST fail (rc=5)
        hf_mon = self.q / "handover-monitor-2026-12-20-old11111-1111aaaa.md"
        hf_mon.write_text("# handover", encoding="utf-8")
        with patch.object(queue, "STATE_DIR", self.q), patch.object(queue, "NV_LANES_FILE", self.q / "nv_lanes.json"):
            self.assertEqual(queue.bind_role("monitor", "cid-old-1111"), 0)
            self.assertEqual(queue.abort_handover(str(hf_mon), "cid-old-1111", role="monitor"), 0)
            self.assertFalse(hf_mon.exists())
            self.assertTrue(hf_mon.with_name(hf_mon.name + ".aborted").is_file())
            self.assertEqual(
                queue.bind_role("monitor", "cid-new-2222", replace="cid-old-1111", handover_file=str(hf_mon)),
                5,
            )
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-old-1111")

            # 2) Reverse order: new wins lock first -> old abort_handover MUST return 5 (HANDOVER_ALREADY_TAKEN_OVER)
            hf_mon2 = self.q / "handover-monitor-2026-12-20-old11112-2222bbbb.md"
            hf_mon2.write_text("# handover2", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("monitor", "cid-new-2222", replace="cid-old-1111", handover_file=str(hf_mon2)),
                0,
            )
            self.assertEqual(queue.abort_handover(str(hf_mon2), "cid-old-1111", role="monitor"), 5)
            self.assertTrue(hf_mon2.is_file())
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-new-2222")

            # 3) Lane (NV104): old aborts handover under NV_LANES_FILE lock -> late enroll_nv_lane MUST fail (rc=5)
            hf_lane = self.q / "handover-NV104-2026-12-20-old33333-3333cccc.md"
            hf_lane.write_text("# lane handover", encoding="utf-8")
            self.assertEqual(queue.enroll_nv_lane("NV104", "cid-lane-3333", track="t", owner="im-iclr"), 0)
            self.assertEqual(queue.abort_handover(str(hf_lane), "cid-lane-3333", lane="NV104"), 0)
            self.assertEqual(
                queue.enroll_nv_lane("NV104", "cid-lane-4444", track="t", replace="cid-lane-3333",
                                     owner="im-iclr", handover_file=str(hf_lane)),
                5,
            )
            lanes = json.loads((self.q / "nv_lanes.json").read_text(encoding="utf-8"))["lanes"]
            self.assertEqual(lanes[0]["cid"], "cid-lane-3333")

            # 4) Reverse order for lane: new wins lock first -> old abort_handover returns 5
            hf_lane2 = self.q / "handover-NV104-2026-12-20-old33334-b2c3d4e5.md"
            hf_lane2.write_text("# lane handover 2", encoding="utf-8")
            self.assertEqual(
                queue.enroll_nv_lane("NV104", "cid-lane-4444", track="t", replace="cid-lane-3333",
                                     owner="im-iclr", handover_file=str(hf_lane2)),
                0,
            )
            self.assertEqual(queue.abort_handover(str(hf_lane2), "cid-lane-3333", lane="NV104"), 5)
            lanes = json.loads((self.q / "nv_lanes.json").read_text(encoding="utf-8"))["lanes"]
            self.assertEqual(lanes[0]["cid"], "cid-lane-4444")

            # 5) Strict handover filename allowlist: abort_handover / bind_role MUST refuse non-handover state files
            self.assertEqual(queue.abort_handover(str(self.q / "repo_manager_id.txt"), "cid-new-2222", role="monitor"), 2)
            self.assertEqual(queue.abort_handover(str(self.q / "nv_lanes.json"), "cid-lane-4444", lane="NV104"), 2)
            self.assertEqual(
                queue.bind_role("monitor", "cid-evil-9999", replace="cid-new-2222",
                                handover_file=str(self.q / "repo_manager_id.txt")),
                5,
            )
            self.assertTrue((self.q / "repo_manager_id.txt").is_file())
            self.assertTrue((self.q / "nv_lanes.json").is_file())
            self.assertFalse((self.q / "repo_manager_id.txt.aborted").exists())

            # 6) Same-day retry with unique attempt hex: aborted attempt A CANNOT resurrect via retry B's new file
            hf_a = self.q / "handover-monitor-2026-12-20-new22222-aaaa1111.md"
            hf_b = self.q / "handover-monitor-2026-12-20-new22222-bbbb2222.md"
            hf_a.write_text("# attempt A", encoding="utf-8")
            self.assertEqual(queue.abort_handover(str(hf_a), "cid-new-2222", role="monitor"), 0)
            hf_b.write_text("# attempt B", encoding="utf-8")
            # Late A using its own aborted filename still MUST fail (rc=5)
            self.assertEqual(
                queue.bind_role("monitor", "cid-late-a111", replace="cid-new-2222", handover_file=str(hf_a)),
                5,
            )
            # Retry B using its distinct unique filename succeeds (rc=0)
            self.assertEqual(
                queue.bind_role("monitor", "cid-good-b222", replace="cid-new-2222", handover_file=str(hf_b)),
                0,
            )
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-good-b222")

            # 7) Sub-manager (im-iclr) & pipeline upgrade (upgrade) share the exact same locked bind_role/abort_handover
            self.assertEqual(queue.bind_role("im-iclr", "cid-im-old1"), 0)
            self.assertEqual((self.q / "idea_manager_im_iclr_id.txt").read_text(encoding="utf-8").strip(), "cid-im-old1")
            hf_im1 = self.q / "handover-im-iclr-2026-12-20-imold111-1111aaaa.md"
            hf_im1.write_text("# im handover 1", encoding="utf-8")
            self.assertEqual(queue.abort_handover(str(hf_im1), "cid-im-old1", role="im-iclr"), 0)
            self.assertEqual(
                queue.bind_role("im-iclr", "cid-im-new1", replace="cid-im-old1", handover_file=str(hf_im1)),
                5,
            )
            hf_im2 = self.q / "handover-im-iclr-2026-12-20-imold111-2222bbbb.md"
            hf_im2.write_text("# im handover 2", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("im-iclr", "cid-im-new2", replace="cid-im-old1", handover_file=str(hf_im2)),
                0,
            )
            self.assertEqual(queue.abort_handover(str(hf_im2), "cid-im-old1", role="im-iclr"), 5)
            self.assertEqual((self.q / "idea_manager_im_iclr_id.txt").read_text(encoding="utf-8").strip(), "cid-im-new2")

            self.assertEqual(queue.bind_role("upgrade", "cid-upg-old1"), 0)
            self.assertEqual((self.q / "pipeline_optimizer_id.txt").read_text(encoding="utf-8").strip(), "cid-upg-old1")
            # Cross-role conflict refused: cannot reuse im-iclr CID as upgrade or as a lane
            self.assertEqual(queue.bind_role("upgrade", "cid-im-new2", replace="cid-upg-old1"), 5)
            self.assertEqual(queue.enroll_nv_lane("NV109", "cid-upg-old1", track="t"), 5)
            hf_upg = self.q / "handover-upgrade-2026-12-20-upgold11-3333cccc.md"
            hf_upg.write_text("# upgrade handover", encoding="utf-8")
            self.assertEqual(queue.abort_handover(str(hf_upg), "cid-upg-old1", role="upgrade"), 0)
            self.assertEqual(
                queue.bind_role("upgrade", "cid-upg-new1", replace="cid-upg-old1", handover_file=str(hf_upg)),
                5,
            )
            hf_upg2 = self.q / "handover-upgrade-2026-12-20-upgold11-4444dddd.md"
            hf_upg2.write_text("# upgrade handover 2", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("upgrade", "cid-upg-new2", replace="cid-upg-old1", handover_file=str(hf_upg2)),
                0,
            )
            self.assertEqual(queue.abort_handover(str(hf_upg2), "cid-upg-old1", role="upgrade"), 5)
            self.assertEqual((self.q / "pipeline_optimizer_id.txt").read_text(encoding="utf-8").strip(), "cid-upg-new2")

            # 8) P1-1a: Recreating a file with the SAME name after abort MUST still be blocked by .aborted tombstone
            hf_a.write_text("# recreated same name", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("monitor", "cid-resurrect-1", replace="cid-good-b222", handover_file=str(hf_a)),
                5,
            )
            hf_lane.write_text("# recreated lane same name", encoding="utf-8")
            self.assertEqual(
                queue.enroll_nv_lane("NV104", "cid-lane-5555", track="t", replace="cid-lane-4444",
                                     handover_file=str(hf_lane)),
                5,
            )

            # 9) P1-1b & P1-1c: Typo / nonexistent handover returns rc=2 (never fake 0); missing 8-hex rejected;
            #    cross-role AND prefix-overlapping owner names strictly rejected
            self.assertEqual(
                queue.abort_handover(
                    str(self.q / "handover-monitor-2026-12-20-good2222-9999aaaa.md"),
                    "cid-good-b222",
                    role="monitor",
                ),
                2,
            )
            self.assertEqual(
                queue.abort_handover(
                    str(self.q / "handover-NV104-2026-12-20-lane4444-9999bbbb.md"),
                    "cid-lane-4444",
                    lane="NV104",
                ),
                2,
            )
            # Legacy filename missing 8-hex attempt suffix is rejected
            hf_nohex = self.q / "handover-monitor-2026-12-20-good2222.md"
            hf_nohex.write_text("# missing hex", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("monitor", "cid-nohex-1", replace="cid-good-b222", handover_file=str(hf_nohex)),
                5,
            )
            self.assertEqual(queue.abort_handover(str(hf_nohex), "cid-good-b222", role="monitor"), 2)
            # Idempotent re-abort of already-aborted file still returns 0
            self.assertEqual(queue.abort_handover(str(hf_upg), "cid-upg-new2", role="upgrade"), 0)
            # Cross-role misuse: monitor handover cannot be used or aborted by upgrade / NV104
            hf_cross = self.q / "handover-monitor-2026-12-20-good2222-eeee5555.md"
            hf_cross.write_text("# monitor only", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("upgrade", "cid-upg-new3", replace="cid-upg-new2", handover_file=str(hf_cross)),
                5,
            )
            self.assertEqual(
                queue.enroll_nv_lane("NV104", "cid-lane-6666", track="t", replace="cid-lane-4444",
                                     handover_file=str(hf_cross)),
                5,
            )
            self.assertEqual(queue.abort_handover(str(hf_cross), "cid-upg-new2", role="upgrade"), 2)
            self.assertTrue(hf_cross.is_file())
            # Exact owner parsing blocks prefix-overlapping names:
            # idea-manager vs idea-manager-1, im-foo vs im-foo-bar, NV104 vs NV104-extra
            self.assertEqual(queue.bind_role("idea-manager", "cid-imbase-1"), 0)
            hf_im1_ov = self.q / "handover-idea-manager-1-2026-12-20-old11111-a1b2c3d4.md"
            hf_im1_ov.write_text("# idea-manager-1 only", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("idea-manager", "cid-imbase-2", replace="cid-imbase-1", handover_file=str(hf_im1_ov)),
                5,
            )
            self.assertEqual(queue.abort_handover(str(hf_im1_ov), "cid-imbase-1", role="idea-manager"), 2)
            self.assertTrue(hf_im1_ov.is_file())

            self.assertEqual(queue.bind_role("im-foo", "cid-imfoo-1"), 0)
            hf_foobar_ov = self.q / "handover-im-foo-bar-2026-12-20-old22222-b2c3d4e5.md"
            hf_foobar_ov.write_text("# im-foo-bar only", encoding="utf-8")
            self.assertEqual(
                queue.bind_role("im-foo", "cid-imfoo-2", replace="cid-imfoo-1", handover_file=str(hf_foobar_ov)),
                5,
            )
            self.assertEqual(queue.abort_handover(str(hf_foobar_ov), "cid-imfoo-1", role="im-foo"), 2)
            self.assertTrue(hf_foobar_ov.is_file())

            hf_nv_ov = self.q / "handover-NV104-extra-2026-12-20-old33333-c3d4e5f6.md"
            hf_nv_ov.write_text("# NV104-extra only", encoding="utf-8")
            self.assertEqual(
                queue.enroll_nv_lane("NV104", "cid-lane-7777", track="t", replace="cid-lane-4444",
                                     handover_file=str(hf_nv_ov)),
                5,
            )
            self.assertEqual(queue.abort_handover(str(hf_nv_ov), "cid-lane-4444", lane="NV104"), 2)
            self.assertTrue(hf_nv_ov.is_file())

            # 10) P1-3 & P2-b: Legacy hyphen manager alias is honored by bind_role/abort_handover and cleanly migrated;
            #     corrupt unrelated manager file does NOT break bind_role("upgrade", ...)
            (self.q / "idea_manager_im_iclr_id.txt").unlink()
            legacy_alias = self.q / "idea_manager_im-iclr_id.txt"
            legacy_alias.write_text("cid-legacy-im", encoding="utf-8")
            (self.q / "idea_manager_im_corrupt_id.txt").write_bytes(b"\xff\xfe\x00bad")
            # Wrong --replace MUST be refused even when only legacy alias exists
            self.assertEqual(queue.bind_role("im-iclr", "cid-im-migrated", replace="cid-wrong-999"), 5)
            # abort_handover sees legacy alias owner
            hf_leg = self.q / "handover-im-iclr-2026-12-20-legacy11-ffff6666.md"
            hf_leg.write_text("# legacy abort", encoding="utf-8")
            self.assertEqual(queue.abort_handover(str(hf_leg), "cid-legacy-im", role="im-iclr"), 0)
            # Controlled migration with correct --replace succeeds and cleans up legacy alias
            self.assertEqual(queue.bind_role("im-iclr", "cid-im-migrated", replace="cid-legacy-im"), 0)
            self.assertEqual((self.q / "idea_manager_im_iclr_id.txt").read_text(encoding="utf-8").strip(), "cid-im-migrated")
            self.assertFalse(legacy_alias.exists())
            # Unrelated upgrade bind tolerates corrupt manager file
            self.assertEqual(queue.bind_role("upgrade", "cid-upg-new4", replace="cid-upg-new2"), 0)

            # 11) P1-4: Real concurrent bind_role vs enroll_nv_lane for the SAME CID under shared global lock order
            import threading
            same_cid = "cid-race-7777"
            barrier = threading.Barrier(2)
            rcs: list[int] = []
            rc_lock = threading.Lock()

            def _run_role():
                barrier.wait()
                r = queue.bind_role("auditor", same_cid)
                with rc_lock:
                    rcs.append(r)

            def _run_lane():
                barrier.wait()
                r = queue.enroll_nv_lane("NV999", same_cid, track="race")
                with rc_lock:
                    rcs.append(r)

            t1 = threading.Thread(target=_run_role)
            t2 = threading.Thread(target=_run_lane)
            t1.start()
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
            self.assertEqual(sorted(rcs), [0, 5], f"expected exactly one winner under shared lock, got {rcs}")

            # 12) P2-a: 6-char CID bound by bind_role is also monitored by _check_hub_context_watermarks
            short_cid = "ab1234"
            self.assertEqual(queue.bind_role("controller", short_cid), 0)
            brain = self.q / "brain_short"
            log_dir = brain / short_cid / ".system_generated" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "transcript.jsonl").write_text(
                json.dumps({"input_tokens": 5000, "cache_read_tokens": 560_000}) + "\n",
                encoding="utf-8",
            )
            warns = queue._check_hub_context_watermarks(brain)
            self.assertTrue(any("lead_controller(ab1234:" in w and "[SOFT]" in w for w in warns), warns)

            # 13) P1-3a: Target role read failure (persistent PermissionError) MUST block with rc=4 for bind & abort
            orig_id_text = queue._id_text
            def _fail_target_alias(path):
                if path.name.lower() == "idea_manager_im_iclr_id.txt":
                    raise PermissionError("persistent lock on target role id")
                return orig_id_text(path)
            hf_perm = self.q / "handover-im-iclr-2026-12-20-immi1111-1234abcd.md"
            hf_perm.write_text("# perm test", encoding="utf-8")
            with patch.object(queue, "_id_text", side_effect=_fail_target_alias):
                self.assertEqual(queue.bind_role("im-iclr", "cid-im-blocked", replace="cid-wrong-999"), 4)
                self.assertEqual(queue.abort_handover(str(hf_perm), "cid-im-migrated", role="im-iclr"), 4)
            self.assertTrue(hf_perm.is_file())

            # 14) P1-3b: Windows case-variant alias (idea_manager_im_CASE_id.txt -> idea_manager_im_case_id.txt)
            #     MUST NOT unlink the just-written canonical ID file!
            upper_alias = self.q / "idea_manager_im_CASE_id.txt"
            upper_alias.write_text("cid-case-old1", encoding="utf-8")
            self.assertEqual(queue.bind_role("im-case", "cid-case-new1", replace="cid-case-old1"), 0)
            canon_case = self.q / "idea_manager_im_case_id.txt"
            self.assertTrue(canon_case.is_file())
            self.assertEqual(canon_case.read_text(encoding="utf-8").strip(), "cid-case-new1")

            # 15) P1-3a (directory enumeration failure): os.scandir PermissionError on target dynamic manager
            #     MUST propagate and return rc=4 for BOTH bind_role and abort_handover (never silently treat as empty!)
            (self.q / "idea_manager_im_case_id.txt").unlink()
            leg_scan = self.q / "idea_manager_im-scan_id.txt"
            leg_scan.write_text("cid-scan-old1", encoding="utf-8")
            hf_scan = self.q / "handover-im-scan-2026-12-20-scan1111-abcd1234.md"
            hf_scan.write_text("# scan test", encoding="utf-8")
            with patch.object(queue.os, "scandir", side_effect=PermissionError("dir enum blocked")):
                self.assertEqual(queue.bind_role("im-scan", "cid-scan-new1", replace="cid-wrong-999"), 4)
                self.assertEqual(queue.abort_handover(str(hf_scan), "cid-scan-old1", role="im-scan"), 4)
            self.assertTrue(hf_scan.is_file())

            # 16) P1-3b (rollback on post-write readback failure): os.replace succeeds, then readback fails ->
            #     bind_role returns 4 AND rolls back repo_manager_id.txt to prior owner so old window abort_handover returns 0!
            hf_rb = self.q / "handover-monitor-2026-12-20-good2222-beef1234.md"
            hf_rb.write_text("# rollback test", encoding="utf-8")
            before_bindings = json.loads((self.q / "role_bindings.json").read_text(encoding="utf-8"))
            real_id_text = queue._id_text
            tripped = {"post_write": False}
            def _fail_post_write_readback(path):
                val = real_id_text(path)
                if path.name == "repo_manager_id.txt" and val == "cid-rb-new999":
                    tripped["post_write"] = True
                    raise PermissionError("simulated AV lock on post-write readback")
                return val
            with patch.object(queue, "_id_text", side_effect=_fail_post_write_readback):
                self.assertEqual(
                    queue.bind_role("monitor", "cid-rb-new999", replace="cid-good-b222", handover_file=str(hf_rb)),
                    4,
                )
            self.assertTrue(tripped["post_write"])
            # Rolled back cleanly: both id file AND role_bindings.json still point to cid-good-b222
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-good-b222")
            after_bindings = json.loads((self.q / "role_bindings.json").read_text(encoding="utf-8"))
            self.assertEqual(after_bindings["monitor"]["cid"], before_bindings["monitor"]["cid"])
            # Old window can now cleanly abort handover (rc=0) instead of being misclassified as taken over!
            self.assertEqual(queue.abort_handover(str(hf_rb), "cid-good-b222", role="monitor"), 0)
            self.assertFalse(hf_rb.exists())
            self.assertTrue(hf_rb.with_name(hf_rb.name + ".aborted").is_file())

            # 17) P1-3b (disk-full during staging & metadata UTF-8 encode error):
            #     Pre-staging MUST fail cleanly with rc=4 BEFORE touching live idf or role_bindings.json!
            hf_df = self.q / "handover-monitor-2026-12-20-good2222-dead1234.md"
            hf_df.write_text("# disk full test", encoding="utf-8")
            orig_write_bytes = Path.write_bytes
            def _fail_bfile_stage(self_p, raw):
                if self_p.name.startswith("role_bindings.json.") and self_p.name.endswith(".tmp"):
                    raise OSError(28, "no space left on device")
                return orig_write_bytes(self_p, raw)
            with patch.object(Path, "write_bytes", autospec=True, side_effect=_fail_bfile_stage):
                self.assertEqual(
                    queue.bind_role("monitor", "cid-df-new999", replace="cid-good-b222", handover_file=str(hf_df)),
                    4,
                )
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-good-b222")
            # Surrogate codepoint in existing role_bindings.json triggers UnicodeEncodeError in Stage Phase -> rc=4, untouched idf
            bfile_p = self.q / "role_bindings.json"
            saved_bfile_text = bfile_p.read_text(encoding="utf-8")
            bad_bdata = json.loads(saved_bfile_text)
            bad_bdata["other"] = {"value": "\ud800"}
            bfile_p.write_text(json.dumps(bad_bdata, ensure_ascii=True), encoding="utf-8")
            self.assertEqual(
                queue.bind_role("monitor", "cid-enc-new99", replace="cid-good-b222", handover_file=str(hf_df)),
                4,
            )
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-good-b222")
            bfile_p.write_text(saved_bfile_text, encoding="utf-8")
            # Metadata os.replace failure after idf commit rolls back via pre-staged rb_tmp without needing new disk writes!
            orig_os_replace = queue.os.replace
            def _fail_bfile_replace(src, dst):
                if Path(dst).name == "role_bindings.json":
                    raise OSError(28, "simulated replace failure")
                return orig_os_replace(src, dst)
            with patch.object(queue.os, "replace", side_effect=_fail_bfile_replace):
                self.assertEqual(
                    queue.bind_role("monitor", "cid-rep-new99", replace="cid-good-b222", handover_file=str(hf_df)),
                    4,
                )
            self.assertEqual((self.q / "repo_manager_id.txt").read_text(encoding="utf-8").strip(), "cid-good-b222")
            self.assertEqual(queue.abort_handover(str(hf_df), "cid-good-b222", role="monitor"), 0)

            # 18) Double fault: metadata replace fails AND rollback replace is blocked by file lock ->
            #     rb_tmp recovery backup MUST be preserved byte-for-byte (not deleted by cleanup!)
            hf_dbl = self.q / "handover-monitor-2026-12-20-good2222-cafe1234.md"
            hf_dbl.write_text("# double fault test", encoding="utf-8")
            orig_bytes = (self.q / "repo_manager_id.txt").read_bytes()
            def _fail_bfile_and_rb_replace(src, dst):
                src_name = Path(src).name
                dst_name = Path(dst).name
                if dst_name == "role_bindings.json":
                    raise OSError(28, "simulated bfile replace failure")
                if src_name.endswith(".rb.tmp"):
                    raise PermissionError("simulated lock blocking rollback replace")
                return orig_os_replace(src, dst)
            with patch.object(queue.os, "replace", side_effect=_fail_bfile_and_rb_replace):
                self.assertEqual(
                    queue.bind_role("monitor", "cid-dbl-new99", replace="cid-good-b222", handover_file=str(hf_dbl)),
                    4,
                )
            rb_backups = list(self.q.glob("repo_manager_id.txt.*.rb.tmp"))
            self.assertEqual(len(rb_backups), 1, f"expected preserved rollback backup, got {rb_backups}")
            self.assertEqual(rb_backups[0].read_bytes(), orig_bytes)
            # Other staged tmp files were cleaned up
            self.assertEqual(list(self.q.glob("role_bindings.json.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
