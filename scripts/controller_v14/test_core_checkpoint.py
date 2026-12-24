"""Tests use temporary fixtures, never the live review directory."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import core_checkpoint as cp
import focus
import pulse

MARK = "2026-12-22 CPL-v497 核心重审｜目标量｜双端→液端｜某表｜待双向复核"


class Core(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "core_review" / "review.py"
        self.script.parent.mkdir()

    def progress(self, number, content):
        p = self.root / "A2R-CPL" / f"v{number}" / "progress.md"
        p.parent.mkdir(parents=True)
        p.write_text(content, encoding="utf-8")

    def test_marker_survives_rotation_and_replay(self):
        self.progress(543, MARK.replace("液端", "历史"))
        self.progress(545, "接单\n" + MARK)
        self.progress(546, MARK.replace("｜", "|"))
        self.progress(547, MARK.replace("液端", "固端"))
        self.progress(548, "仅改名，接续")
        found, errors = cp.marks(self.root, {"CPL"})
        self.assertEqual(errors, [])
        self.assertEqual(len(found), 2)
        self.assertEqual(next(iter(found.values())), ["CPL/v545/progress.md#2", "CPL/v546/progress.md#1"])

    def test_missing_or_partial_progress(self):
        self.progress(545, "核心重审｜目标量")
        (self.root / "A2R-CPL/v546").mkdir()
        found, errors = cp.marks(self.root, {"CPL"})
        self.assertEqual(len(found), 1)
        self.assertEqual(len(errors), 2)

    def test_missing_or_failed_register_keeps_marker(self):
        self.progress(545, MARK)
        for script in [None, "", "raise SystemExit(2)"]:
            with self.subTest(script=script), redirect_stdout(io.StringIO()) as out:
                if script is not None:
                    self.script.write_text(script, encoding="utf-8")
                self.assertEqual(cp.show({"CPL"}, root=self.root), 3)
                self.assertIn("待核", out.getvalue())
                self.assertIn("v545", out.getvalue())

    def test_single_status_in_its_directory(self):
        self.script.write_text("import sys, pathlib\nassert sys.argv[1:] == ['status']\n"
                               "assert pathlib.Path.cwd() == pathlib.Path(__file__).parent\n"
                               "assert sys.dont_write_bytecode\nprint('pending')", encoding="utf-8")
        self.assertEqual(cp.register(self.root), "pending")
        self.assertEqual(list(self.script.parent.iterdir()), [self.script])

    def test_unmatched_changed_and_previously_linked(self):
        self.progress(545, MARK)
        log = self.root / "controller_v14/renewal_20261219/events.jsonl"
        log.parent.mkdir(parents=True)
        log.touch()
        found, _ = cp.marks(self.root, {"CPL"})
        (_, text), refs = next(iter(found.items()))
        def check(output):
            return cp.reconcile(self.root, found, output, {"CPL"})
        self.assertTrue(check("NV10-01-v544 pending"))
        event = dict(event="core_review_link", marker_ref=refs[0], lane="CPL",
                     marker_sha256=cp.sha256(text.encode()).hexdigest(), case_id="NV10-01-v544")
        log.write_text(cp.json.dumps(event), encoding="utf-8")
        self.assertFalse(check("NV10-01-v544 pending"))
        self.assertFalse(check("NV10-01-v544 discussed"))
        self.assertTrue(check("NV10-02-v889 discussed"))
        found = {("CPL", "变更"): refs}
        self.assertTrue(check("NV10-01-v544 discussed"))
        found = {}
        self.assertTrue(check("NV10-01-v544 discussed"))

    def test_timeout_is_unresolved(self):
        self.script.touch()
        with patch.object(cp.subprocess, "run", side_effect=subprocess.TimeoutExpired("status", 15)) as call:
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cp.show(set(), root=self.root), 3)
            call.assert_called_once()
            self.assertIn("待核", out.getvalue())

    def test_only_eligible_lanes_and_full_mode(self):
        with patch.object(cp, "show", return_value=3) as show:
            self.assertEqual(focus.main(["core"]), 3)
            show.assert_called_once_with(pulse.LANES.keys() - pulse.AUTO_HOLD.keys(), True)
        with patch.object(cp, "reminder") as hint:
            for code in pulse.AUTO_HOLD:
                focus.active_lane_hint(code)
            hint.assert_not_called()
            for code in pulse.LANES.keys() - pulse.AUTO_HOLD.keys():
                focus.active_lane_hint(code)
            self.assertEqual(hint.call_count, len(pulse.LANES.keys() - pulse.AUTO_HOLD.keys()))

    def test_default_root_points_to_runtime_parent_not_scripts(self):
        from controller_paths import runtime_root

        expected_root = runtime_root(Path(cp.__file__).resolve().parent).parent
        self.assertEqual(cp.ROOT, expected_root)
        self.assertNotEqual(cp.ROOT, Path(cp.__file__).resolve().parent.parent)
        self.assertEqual(cp.ROOT.parts[-2:], ("_scratch", "codex_a2r_physics_20261218"))

        # Calling cp.show without root= uses cp.ROOT dynamically and succeeds when linked cleanly
        self.progress(545, MARK)
        log = self.root / "controller_v14" / "renewal_20261219" / "events.jsonl"
        log.parent.mkdir(parents=True)
        found, _ = cp.marks(self.root, {"CPL"})
        (_, text), refs = next(iter(found.items()))
        event = dict(event="core_review_link", marker_ref=refs[0], lane="CPL",
                     marker_sha256=cp.sha256(text.encode()).hexdigest(), case_id="NV10-01-v545")
        log.write_text(cp.json.dumps(event), encoding="utf-8")
        self.script.write_text("print('NV10-01-v545 pending')\n", encoding="utf-8")
        with patch.object(cp, "ROOT", self.root), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cp.show({"CPL"}), 0, out.getvalue())
