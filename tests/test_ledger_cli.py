"""Exercise the real registration and lint commands against a temporary ledger."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts import audit_preflight, ledger_cli, lint_repo_hygiene


class LedgerIdTests(unittest.TestCase):
    def test_watch_id_formats(self):
        valid = (
            "G-F-JEPA261217A-001",
            "G-B-R261216A-001",
            "G-D01-AUTO1234ABCD123456ABCDEF-001",
            "G-D01-TEST_BATCH-R012-002",
            "G-B-17",
            "NV3-09",
        )
        invalid = (
            "G-X01-BATCH-001", "G-D-BATCH-001", "G-D01-../BATCH-001",
            "G-F-BATCH", "G-F-BATCH-01", "G-B-batch-001", "NV3-BATCH-001",
        )
        for idea_id in valid:
            with self.subTest(idea_id=idea_id):
                self.assertIsNotNone(ledger_cli.ALLOWED_ID_RE.fullmatch(idea_id))
        for idea_id in invalid:
            with self.subTest(idea_id=idea_id):
                self.assertIsNone(ledger_cli.ALLOWED_ID_RE.fullmatch(idea_id))

    def test_registration_passes_four_way_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write(rel, content):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

            (root / "scripts").mkdir()
            for module in (audit_preflight, ledger_cli, lint_repo_hygiene):
                shutil.copy(module.__file__, root / "scripts")
            for rel in lint_repo_hygiene.CORE_DOCS_NO_OVERCLAIM:
                write(rel, "")
            for rel in lint_repo_hygiene.REQUIRED_CAPPED_FILES:
                write(rel, "> " + lint_repo_hygiene.CAP_MARKERS[0] + "\n")

            seed = "NV3-09"
            label = ledger_cli.TAG_TO_LABEL["memory"]
            seed_artifacts = sorted({
                "/".join(Path(rel).parts[:2]) + "/"
                for rel in lint_repo_hygiene.REQUIRED_CAPPED_FILES
                if Path(rel).parts[0] in ("ideas", "experiments")
            })
            write("docs/ideas/master_idea_ledger.json", json.dumps({
                "ideas": [{"id": seed, "category": label, "evidence_level": "L1_RESERVE",
                           "artifacts": seed_artifacts}],
            }))
            write("dashboard/idea_tags.json", json.dumps({
                "assignments": {seed: {"primary": "memory"}},
            }))
            write("docs/MASTER_IDEA_LEDGER.md", f"| `L1_STAGED` | **`{seed}`** | Seed |\n")
            write("docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md", f"## 二、\n| **{label}** |\n## 三、\n")
            for idea_id in ("G-F-TEST_RUN-001", "G-D01-TEST_RUN-R007-002"):
                result = subprocess.run(
                    [sys.executable, "-X", "utf8", "scripts/ledger_cli.py", "register",
                     "--id", idea_id, "--name", "Fixture", "--pool", "Test",
                     "--primary-tag", "memory", "--dir", "experiments/fixture",
                     "--thesis", "Test registration", "--level", "L1_RESERVE", "--status", "L1_RESERVE"],
                    cwd=root, env=dict(os.environ, AUTO_RESEARCH_MODE="explore"),
                    capture_output=True, text=True, encoding="utf-8", timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("LINT_PASS", result.stdout)
            master = (root / "docs/MASTER_IDEA_LEDGER.md").read_text(encoding="utf-8")
            self.assertLess(master.index("G-F-TEST_RUN-001"), master.index("G-D01-TEST_RUN-R007-002"))
