"""Local-only evidence checks. All records are synthetic and in a temporary directory."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.offline_queue import inspect_dispatch as audit


class FrozenDispatchTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.claim = self.root / "probe.claim.json"
        self.result = self.root / "results.json"
        self.job = self.root / "results.json.pending"
        self.dispatch = self.root / "results.json.dispatch"
        self.key = "TEST@v1:probe"
        self.attempt = "012345abcdef"
        self.exit = self.root / f"probe.attempt-{self.attempt}.exit.json"
        self.receipt = self.root / f"probe.attempt-{self.attempt}.json"
        self.write(self.root / "probe.request.json", key=self.key)
        self.write(self.claim, key=self.key, stage="probe", attempt=self.attempt,
                   status="NEEDS_RECONCILE", attempt_receipt=str(self.receipt), attempt_exit=str(self.exit))
        self.write(self.exit, attempt=self.attempt, rc=0)
        self.write(self.receipt, key=self.key, status="NEEDS_RECONCILE", cost=None)

    def write(self, p, **fields):
        p.write_text(json.dumps(fields), encoding="utf-8")

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.root.iterdir()}

    def test_no_pending_is_not_clearance(self):
        before = self.snapshot()
        report = audit.inspect(self.claim, self.result)
        self.assertTrue(report["hold"])
        self.assertEqual(report["exit"], 0)
        self.assertEqual(report["transport"], "NO_LOCAL_RECORD")
        self.assertEqual(report["billing"], "UNVERIFIED")
        self.assertEqual(report["remote"], "UNVERIFIED")
        self.assertEqual(report, audit.inspect(self.claim, self.result))
        self.assertEqual(before, self.snapshot())

    def test_local_records_cannot_release_and_disagreement_fails_closed(self):
        fields = dict(job="sample", attempt="a"*32, request="b"*64, node="boden-4090d", source_sha="c"*40)
        self.write(self.dispatch, **fields, phase="JOB_UNCONFIRMED")
        self.write(self.job, **fields)
        self.assertTrue(audit.inspect(self.claim, self.result)["hold"])
        self.write(self.job, **dict(fields, attempt="different"))
        before = self.snapshot()
        with patch.object(sys, "argv", ["inspect", "--claim", str(self.claim), "--local-json", str(self.result)]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(audit.main(), 2)
        self.assertTrue(json.loads(output.getvalue())["hold"])
        self.assertEqual(before, self.snapshot())

    def test_stale_and_missing_evidence(self):
        self.write(self.exit, attempt="another", rc=0)
        with self.assertRaisesRegex(ValueError, "exit mismatch"):
            audit.inspect(self.claim)
        self.exit.unlink()
        self.receipt.unlink()
        report = audit.inspect(self.claim)
        self.assertEqual((report["exit"], report["receipt"], report["hold"]), ("MISSING", "MISSING", True))
