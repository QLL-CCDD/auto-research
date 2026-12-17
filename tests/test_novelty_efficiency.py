"""Offline tests. Never launch P-Accept or fetch research data."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import batch_novelty_fetch as novelty


class NoveltyEfficiency(unittest.TestCase):
    def test_partial_scan_keeps_candidates_and_names_failed_venues(self):
        def run(cmd, **kw):
            venue = cmd[cmd.index("--venue") + 1]
            if venue == "RSS":
                raise subprocess.TimeoutExpired(cmd, 45)
            if venue == "ICRA":
                raise OSError()
            stdout = {
                "ICML": "ICML 2026 accepted peers\n 1 0.25 poster Full title\n  https://example.org/paper\n",
                "CORL": "ICML 2026 accepted peers\n 1 0.5 poster Wrong venue",
                "IROS": "IROS 2026 accepted peers\n 1 .. poster Malformed",
                "FAIL": "",
            }[venue]
            return subprocess.CompletedProcess(cmd, int(venue == "FAIL"), stdout)

        with tempfile.TemporaryDirectory() as tmp:
            args = ["fetch", "--out-dir", tmp, "--title", "title", "--abstract", "abstract",
                    "--venues", "ICML,icml, RSS,CoRL,IROS,ICRA,FAIL", "--print-top", "0"]
            output = io.StringIO()
            with patch.object(sys, "argv", args), patch.object(subprocess, "run", side_effect=run) as mock, \
                    contextlib.redirect_stdout(output):
                self.assertEqual(novelty.main(), 0)
            self.assertEqual(mock.call_count, 6)
            self.assertIn("PARTIAL", output.getvalue())
            self.assertNotIn("Full title", output.getvalue())
            data = json.loads((Path(tmp) / "novelty_prefetched_candidates.json").read_bytes())
            digest = (Path(tmp) / "novelty_prefetched_digest.md").read_text(encoding="utf-8")
            self.assertEqual(data["p_accept_venues_scanned"], ["ICML"])
            self.assertEqual(set(data["p_accept_venues_failed"]), {"RSS", "CORL", "IROS", "ICRA", "FAIL"})
            self.assertEqual(len(data["transient_warnings"]), 5)
            self.assertEqual(data["candidates"][0]["url"], "https://example.org/paper")
            self.assertIn("P-Accept INCOMPLETE", digest)
            self.assertIn("RSS (TimeoutExpired)", digest)
            self.assertIn("Full title", digest)
            self.assertNotIn("Wrong venue", digest)

    def test_missing_gate_and_full_digest(self):
        failures = {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(novelty, "ROOT", Path(tmp)):
            self.assertEqual(novelty.fetch_p_accept_local("topic", "", ["RSS"], failures=failures), [])
        self.assertEqual(failures, {"RSS": "gate missing"})
        rows = [dict(canonical_id=f"ref-{i}", title=f"Paper {i}", abstract="x"*210,
                     primary_category="cs.RO", venue="ICRA", matched_queries=["a", "b"]) for i in range(51)]
        digest = novelty.render_compact_digest_md({"candidates": rows})
        self.assertEqual(digest.count("x"*200+"..."), len(rows))
        for row in rows:
            self.assertIn(row["canonical_id"]+" [cs.RO] ?|ICRA|q=2|"+row["title"]+"\n", digest)
