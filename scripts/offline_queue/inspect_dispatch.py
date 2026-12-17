"""Inspect a frozen host attempt and optional local transport files. No Git, network, locks or writes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def inspect(claim_path: Path, result: Path | None = None) -> dict:
    """Treat the supplied result path as a lead, never as proof that two attempts are related."""
    hashes = {}

    def read(label, path):
        if path.is_symlink():
            raise ValueError("unexpected link")
        data = path.read_bytes()
        obj = json.loads(data)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        hashes[label] = hashlib.sha256(data).hexdigest()
        return obj

    claim = read("claim", claim_path)
    stage, attempt, key = (claim.get(k) for k in ("stage", "attempt", "key"))
    if (stage not in ("probe", "confirm") or claim_path.name != f"{stage}.claim.json"
            or claim.get("status") != "NEEDS_RECONCILE" or not isinstance(key, str) or not key
            or not isinstance(attempt, str) or not re.fullmatch("[a-f0-9]{12}", attempt)):
        raise ValueError("expected frozen host attempt")
    stem = f"{stage}.attempt-{attempt}"
    request = read("request", claim_path.with_name(f"{stage}.request.json"))
    if request.get("key") != key:
        raise ValueError("request mismatch")
    report = dict(hold=True, host_attempt=attempt, stage=stage, hashes=hashes,
                  remote="UNVERIFIED", billing="UNVERIFIED", transport="NOT_SUPPLIED")
    for label, suffix in (("exit", ".exit.json"), ("receipt", ".json")):
        path = claim_path.with_name(stem + suffix)
        if Path(claim["attempt_" + label]).resolve() != path.resolve():
            raise ValueError("attempt path mismatch")
        try:
            obj = read(label, path)
        except FileNotFoundError:
            report[label] = "MISSING"
            continue
        if label == "exit":
            if obj.get("attempt") != attempt or type(obj.get("rc")) is not int:
                raise ValueError("exit mismatch")
            report["exit"] = obj["rc"]
        else:
            if obj.get("key") != key:
                raise ValueError("receipt mismatch")
            report["receipt"] = "NEEDS_RECONCILE" if obj.get("status") == "NEEDS_RECONCILE" else "UNVERIFIED"
    if result is not None:
        files = {}
        for label in ("dispatch", "pending"):
            try:
                files[label] = read(label, result.with_name(result.name + "." + label))
            except FileNotFoundError:
                pass
        if len(files) == 2:
            for field in ("job", "attempt", "request", "node", "source_sha"):
                value = files["pending"].get(field)
                if not isinstance(value, str) or not value or value != files["dispatch"].get(field):
                    raise ValueError("transport identity mismatch")
        report["transport"] = "LOCAL_RECORDS_ONLY" if files else "NO_LOCAL_RECORD"
        phase = files.get("dispatch", {}).get("phase")
        if phase in ("CHECKING", "NOT_DISPATCHED", "SOURCE_UNCONFIRMED", "JOB_UNCONFIRMED", "SUBMITTED", "HARVESTED"):
            report["local_phase"] = phase
    if hashlib.sha256(claim_path.read_bytes()).hexdigest() != hashes["claim"]:
        raise ValueError("claim changed during inspection")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--local-json", type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.claim, args.local_json)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError):
        print(json.dumps({"hold": True, "error": "MISSING_OR_CONFLICTING_EVIDENCE"}))
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
