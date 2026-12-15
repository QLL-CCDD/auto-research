"""Characterize gate boundaries on synthetic data. No live jobs or ledger writes."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import tier1_harness as h
from scripts import audit_preflight as audit
from scripts.offline_queue import wait_job_done as queue


def probe(root):
    # One baseline, no evidence of a real split.
    try:
        print("gate0", h.evaluate_gate0_probe(.8, {"one": .45}, [], []))
    except ValueError as exc:
        print("gate0 blocked", exc)
    # Small K and tiny n provoke constant samples. Test denominator only.
    print("g37", h.verify_g37_twin_positive_control(
        lambda proxy, real: False, p_true=h.np.array([.5, .5, .5]),
        n_real=1, n_proxy=1, n_reps=300, seed=17))

    # A wrong declared method value whose key is missing from the manifest.
    (root / "raw.json").write_text('{"base": 50, "method": 51}', encoding="utf-8")
    row = dict(name="trial", baseline_sr=50, method_sr=60, json_path="raw.json",
               unit="pct", json_units={"baseline": "pct", "method": "pct"},
               json_keys={"baseline": "base"})
    with patch.object(audit, "ROOT", root):
        for label in ("partial", "complete"):
            (root / "audit_manifest.json").write_text(
                json.dumps({"headlines": [row]}), encoding="utf-8")
            report = audit.Report(label)
            audit.check_manifest(root, report, required=True)
            print(label, report.errors, report.warns)
            row["json_keys"]["method"] = "method"
    public = root / "data_public"
    public.mkdir()
    source = dict(source_arxiv_id="example", is_authors_primary_method=True,
                  n_real_provenance="example")
    (public / "two.json").write_text(json.dumps([source, {}]), encoding="utf-8")
    report = audit.Report("second row missing provenance")
    audit.check_public_data_provenance(root, report)
    print("G38", report.errors, report.warns)

    with patch.object(queue, "REVIEW_QUEUE_FILE", root / "queue.json"):
        queue.manage_review_queue("enqueue", "DEMO", note="r1", version="r1")
        queue.manage_review_queue("resolve", "DEMO", verdict="PASS", version="r1")
        queue.manage_review_queue("enqueue", "DEMO", note="r2", version="r2")
        queue.manage_review_queue("list")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        probe(Path(tmp))
