"""Offline regression tests. All test data and links are created in a private temp directory."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import retention as r


class Guard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.dir = root / "A2R-DIS" / "v1118"
        self.rec = root / "reports"
        self.rec.mkdir()
        self.temp = self.dir / "_transient"
        self.temp.mkdir(parents=True)
        self.testfile = self.temp / "state.npz"
        self.testfile.write_bytes(b"temporary")
        self.brief = self.dir / "brief.md"
        self.brief.write_text("留存｜简记｜已有逐件表｜可清临时\n", encoding="utf8")
        (self.dir / "progress.md").write_text("complete")
        (self.dir / "pairs.csv").write_text("preserved")
        (self.rec / "DIS-v1118.md").write_text("report")
        self.review = self.rec / "DIS-v1118-review.md"
        self.review.write_text("review")
        self.root = root
        self.patch = patch.multiple(r, D=root, RECORDS=self.rec, M=root, VAULT=root/"mainline")
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def reject(self):
        with self.assertRaises((ValueError, OSError)):
            r.cleanup("DIS", 1118, True)
        self.assertTrue(self.testfile.exists())

    def test_apply_and_dryrun(self):
        self.assertEqual(r.cleanup("DIS", 1118), 9)
        self.assertTrue(self.testfile.exists())
        self.assertEqual(r.cleanup("DIS", 1118, True), 9)
        self.assertFalse(self.temp.exists())
        self.assertEqual((self.dir / "pairs.csv").read_text(), "preserved")

    def test_missing_or_stale_review(self):
        os.utime(self.review, (1000000000, 1000000000))
        self.reject()
        self.review.unlink()
        self.reject()

    def test_ambiguous_or_protected(self):
        for v in ("", "留存｜待核｜争议｜可清临时", "留存｜主线｜未收齐｜保留临时",
                  "留存｜简记｜X｜可清临时\n有疑问", "留存｜简记｜X｜可清临时\n留存｜主线｜Y｜保留临时"):
            self.brief.write_text(v, encoding="utf8")
            self.review.touch()
            self.reject()

    def test_protection_flags(self):
        for name in ("KEEP_TEMP", "KEEP_LOCAL", "data.pending", ".incomplete"):
            flag = self.dir / name
            flag.touch()
            self.reject()
            flag.unlink()

    def test_nested_pending(self):
        sub = self.dir / "remote"
        sub.mkdir()
        (sub / "transfer.pending").touch()
        self.reject()

    def test_old_version(self):
        with self.assertRaises(ValueError):
            r.version("DIS", 1116)

    def test_unsupported(self):
        (self.temp / "original.py").touch()
        self.review.touch()
        self.reject()

    def test_mutation_after_review(self):
        t = self.review.stat().st_mtime + 5
        os.utime(self.testfile, (t, t))
        self.reject()

    def test_hardlink(self):
        os.link(self.testfile, self.dir / "keep.npz")
        self.reject()

    @unittest.skipUnless(os.name == "nt", "NTFS junction")
    def test_junction_and_evidence(self):
        from types import SimpleNamespace
        with patch.object(r.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * r.GB)):
            r.prepare("DIS", 1118)
            evidence = self.dir / "_evidence"
            (evidence / "keep.npz").write_bytes(b"keep")
            self.assertEqual(r.size(self.dir)[1], 4)
            with self.assertRaises(ValueError):
                r.prepare("DIS", 1118)
            link = self.temp / "junction"
            import _winapi
            _winapi.CreateJunction(str(evidence.resolve()), str(link))
            try:
                self.reject()
                self.assertEqual((evidence / "keep.npz").read_bytes(), b"keep")
            finally:
                link.rmdir()
                evidence.rmdir()


if __name__ == "__main__":
    unittest.main()

