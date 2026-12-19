"""GPT bridge host: [GPT委托] mail -> one codex exec -> checked reply.json -> reply mail (2026-12-18)."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

OQ = Path(__file__).resolve().parents[1] / "scripts" / "offline_queue"
sys.path.insert(0, str(OQ))

REQ = """---
id: NV12-03-cc1
kind: cross_check
topic: NV12-03
from: auditor
budget_gpuh: 0
---
复核 Stage-0a 的 Oracle 是否可信。
"""


class GptBridgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.q = Path(self.tmp.name, "q")
        self.q.mkdir()
        self.env = mock.patch.dict(os.environ, {"AUTO_RESEARCH_QUEUE_DIR": str(self.q), "AUTO_RESEARCH_MODE": "explore"})
        self.env.start()
        import ar_mail
        import gpt_bridge_host
        self.mail = importlib.reload(ar_mail)
        self.gb = importlib.reload(gpt_bridge_host)
        self.req = Path(self.tmp.name, "exp", "gpt", "NV12-03-cc1", "request.md")
        self.req.parent.mkdir(parents=True)
        self.req.write_text(REQ, encoding="utf-8")
        self.mail.send("NV12", "gpt", "[GPT委托][cross_check] NV12-03 复核", refs=[str(self.req)], push=False, qdir=self.q)
        self.mail.send("NV12", "gpt", "随便问问", push=False, qdir=self.q)  # not a request: left alone

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_tick(self, write_reply):
        def fake_run(argv, **kw):
            self.assertIn("--add-dir", argv)
            self.assertIn("NV12-03-cc1", kw["input"].decode("utf-8"))
            if write_reply:
                (self.req.parent / "reply.json").write_text(json.dumps(
                    {"id": "NV12-03-cc1", "kind": "cross_check", "verdict": "ISSUES", "summary": "Oracle 种子与留出重叠"}),
                    encoding="utf-8")
                (self.req.parent / "reply.md").write_text("# ISSUES\n", encoding="utf-8")
            return mock.Mock(returncode=0)

        def spawn(mid):  # run the worker in-process instead of a detached process
            with mock.patch.object(self.gb.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(self.gb, "resolve_codex", return_value="codex.exe"):
                self.gb.main(["run", "--mail", mid])
            return 4242
        return self.gb.tick(spawn=spawn)

    def test_reply_is_checked_and_mailed_back(self):
        ev = self.run_tick(write_reply=True)
        self.assertTrue(any(e.startswith("STARTED") for e in ev))
        back = self.mail.inbox("auditor", qdir=self.q)
        self.assertEqual(len(back), 1)
        self.assertIn("ISSUES", back[0]["subject"])
        left = self.mail.inbox("gpt", qdir=self.q)
        self.assertEqual([m["subject"] for m in left], ["随便问问"])  # request acked, other mail kept
        self.assertEqual(self.gb.tick(spawn=lambda mid: self.fail("no second run")), [])  # idempotent

    def test_no_reply_twice_becomes_blocked(self):
        self.run_tick(write_reply=False)
        self.assertEqual(self.mail.inbox("auditor", qdir=self.q), [])  # first failure: retry later
        self.gb._mutate(lambda st: [j.update(not_before=0) for j in st["jobs"].values()])
        self.run_tick(write_reply=False)
        back = self.mail.inbox("auditor", qdir=self.q)
        self.assertEqual(len(back), 1)
        self.assertIn("BLOCKED", back[0]["subject"])
        self.assertEqual(json.loads((self.req.parent / "reply.json").read_text(encoding="utf-8"))["verdict"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
