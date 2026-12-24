"""Temporary progress files only. No live dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from pulse import PRE_REQUEST, pre_hold


class PreClose(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.owner = dict(id="current", request=PRE_REQUEST)

    def test_no_request_or_old_binding(self):
        self.assertTrue(pre_hold(dict(id="current"), self.root))
        old = dict(self.owner, id="01a29965-66bd-70e2-a31f-371a9f47da43")
        self.assertTrue(pre_hold(old, self.root))

    def test_scoped_until_actual_close(self):
        marker = "接续｜收束｜" + PRE_REQUEST
        for n, content in [(892, marker), (893, "收尾用「"+marker+"」"), (894, "接续｜继续｜核对")]:
            folder = self.root / f"v{n}"
            folder.mkdir()
            (folder/"progress.md").write_text(content, encoding="utf-8")
        self.assertFalse(pre_hold(self.owner, self.root))
        (self.root/"v894/progress.md").write_text("05:12 | "+marker+"｜已交", encoding="utf-8")
        self.assertTrue(pre_hold(self.owner, self.root))
        self.assertTrue(pre_hold(dict(self.owner, id="successor"), self.root))

    def test_failed_read(self):
        self.assertTrue(pre_hold(self.owner, self.root/"missing"))

    def test_supplement_never_reopens_frozen_threads(self):
        for tid in ("01a29a64-9aaa-7762-8862-b774661d82c1", "01a29a78-e534-7f82-9a9f-8a028a5891a9", ""):
            self.assertTrue(pre_hold(dict(self.owner, id=tid), self.root))
        old = "A2R-PRE-CLOSE-20261222-0455"
        self.assertTrue(pre_hold(dict(self.owner, request=old), self.root))
        folder = self.root / "v893"
        folder.mkdir()
        p = folder / "progress.md"
        p.write_text("接续｜收束｜" + old, encoding="utf-8")
        self.assertFalse(pre_hold(self.owner, self.root))
        p.write_text("接续｜收束｜" + PRE_REQUEST + "｜已交", encoding="utf-8")
        self.assertTrue(pre_hold(self.owner, self.root))

    def test_delivery_survives_stop_and_never_invites_resend(self):
        import json
        from pulse import pre_delivery
        reason = "v895 补实验已收束"
        self.assertIn("不可核", pre_delivery(self.root, reason))
        f = self.root / "delivery.json"
        info = dict(request=PRE_REQUEST, target="f94d5ce2-5861-45f6-a258-d55852138d96")
        f.write_text(json.dumps(info), encoding="utf8")
        self.assertIn("禁预发", pre_delivery(self.root, ""))
        self.assertIn("立即", pre_delivery(self.root, reason))
        (self.root / "delivery-intent.json").touch()
        self.assertIn("禁重发", pre_delivery(self.root, reason))
        info.update(accepted=True, reply=True, verified=True)
        f.write_text(json.dumps(info), encoding="utf8")
        self.assertIn("已核", pre_delivery(self.root, reason))
        info.update(target="elsewhere")
        f.write_text(json.dumps(info), encoding="utf8")
        self.assertIn("冲突", pre_delivery(self.root, reason))
