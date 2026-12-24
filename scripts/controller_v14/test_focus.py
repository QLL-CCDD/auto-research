"""Local unit tests. Fixtures and all output stay in memory or a temporary directory."""
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import focus
import pulse


class Reader(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "scratch" / "private"
        self.d.mkdir(parents=True)
        self.h = self.d.parents[1] / "reports"
        (self.h / "records").mkdir(parents=True)
        mock = patch.multiple(focus, D=self.d, H=self.h)
        mock.start()
        self.addCleanup(mock.stop)

    def make(self, name, text):
        path = self.d / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
        return str(path)

    def run_focus(self, *args, expected=0):
        out = io.StringIO()
        with redirect_stdout(out):
            code = focus.main(args)
        self.assertEqual(code, expected, out.getvalue())
        return out.getvalue()

    def test_distinct_values_and_identical_text(self):
        a = self.make("a.md", "n=16\ngain=+7\n")
        b = self.make("b.md", "n=16\ngain=+7\n")
        c = self.make("c.md", "n=16\ngain=-7\n")
        text = self.run_focus("read", a, b, c)
        self.assertEqual(text.count("gain=+7"), 1)
        self.assertIn("gain=-7", text)
        self.assertIn("同 [1]", text)

    def test_omitted_tail_explicit(self):
        a = self.make("a.md", "value\nfailure")
        b = self.make("b.md", "value")
        text = self.run_focus("read", a, b)
        self.assertIn("failure", text)
        self.assertIn("无其末尾 8 字符", text)

    def test_limit_and_continuation(self):
        a = self.make("a.md", "正例\n反例")
        b = self.make("b.md", "正例")
        text = self.run_focus("read", a, b, "--chars", "2", expected=2)
        self.assertEqual(text.count("未展示完"), 2)
        self.assertIn("反例", self.run_focus("read", a, "--offset", "2"))

    def test_crlf_section(self):
        a = self.make("a.md", "## 一\r\n保留\r\n### 子\r\n子项\r\n## 二\r\n另段")
        text = self.run_focus("read", a, "--section", "一")
        self.assertIn("子项", text)
        self.assertNotIn("另段", text)
        self.run_focus("read", a, "--section", "三", expected=3)

    def test_incomplete_latest_no_fallback(self):
        self.make("A2R-PRE/v2/brief.md", "stale")
        self.make("A2R-PRE/v10/progress.md", "pending")
        text = self.run_focus("lane", "PRE", expected=3)
        self.assertNotIn("stale", text)
        self.assertIn("pending", text)
        self.assertIn("待核", text)

    def test_outside(self):
        path = self.d.parent / "outside.md"
        path.write_text("private_fixture")
        self.assertNotIn("private_fixture", self.run_focus("read", str(path), expected=3))

    def test_batch_keeps_versions(self):
        for v in ("v1", "v2"):
            self.make(f"A2R-PRE/{v}/progress.md", "trial " + v)
            self.make(f"A2R-PRE/{v}/brief.md", "common")
            (self.h / "records" / f"PRE-{v}.md").write_text("common")
        text = self.run_focus("lane", "PRE", "v1", "v2")
        self.assertIn("trial v1", text)
        self.assertIn("trial v2", text)
        self.assertIn("H/records/PRE-v2.md", text)
        self.assertEqual(text.count("common"), 1)

    def test_due_preserves_holds_and_missing_reports(self):
        with patch.object(pulse, "outstanding", return_value="v999"):
            text = self.run_focus("due", "DAM", "BUD", expected=3)
            self.assertIn(pulse.AUTO_HOLD["DAM"], text)
            self.assertIn(pulse.AUTO_HOLD["BUD"], text)
            self.assertEqual(text.count("review_due=v999"), 2)


class Control(TestCase):
    def setUp(self):
        from uuid import uuid4
        identity = dict(controller=str(uuid4()), generation="sample")
        approval = dict(**identity, batch="test", observer=str(uuid4()))
        self.obs = dict(**approval, state="bound")
        roles = {k: str(uuid4()) for k in focus.CODES}
        self.g = dict(**approval, heartbeat=str(uuid4()), state="active", lanes=roles)
        self.b = dict(**identity, heartbeat=self.g["heartbeat"], state="active",
                      lanes={k: dict(id=v) for k, v in roles.items()})
        self.timer = dict(id=self.g["heartbeat"], target_thread_id=self.g["controller"],
                          kind="heartbeat", status="ACTIVE", rrule="FREQ=HOURLY;INTERVAL=1;BYMINUTE=8")

    def check(self, state="ACTIVE"):
        return focus.validate_control(self.b, self.g, self.obs, self.timer, state)

    def test_valid_and_explicit_pause(self):
        self.assertEqual(len(self.check()), 7)
        self.timer["status"] = "PAUSED"
        with self.assertRaises(ValueError):
            self.check()
        self.assertEqual(self.check("PAUSED")["OBS"], self.obs["observer"])

    def test_conflicts(self):
        for data, field in [(self.timer, "target_thread_id"), (self.obs, "observer"),
                            (self.g, "generation"), (self.b["lanes"]["PRE"], "id")]:
            with self.subTest(field=field), patch.dict(data, {field: "stale"}):
                with self.assertRaises(ValueError):
                    self.check()

    def test_distinct_roles(self):
        self.obs["observer"] = self.g["observer"] = self.g["controller"]
        with self.assertRaises(ValueError):
            self.check()
