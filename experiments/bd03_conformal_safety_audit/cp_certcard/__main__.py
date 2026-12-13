#!/usr/bin/env python3
"""CLI entrypoint for CP-CertCard: python -m cp_certcard <manifest.json>."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .auditor import audit_certificate_record


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m cp_certcard <manifest.json>")
        return 1
    manifest_path = Path(sys.argv[1])
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    reports = [audit_certificate_record(r) for r in records]
    counts: dict[str, int] = {}
    for rep in reports:
        counts[rep.overall_verdict] = counts.get(rep.overall_verdict, 0) + 1
        g_str = " | ".join(f"{g.gate.split('_')[0]}:{g.status}" for g in rep.gates)
        print(f"[{rep.overall_verdict:<21}] {rep.paper_id:<10} {rep.short_name:<22} ({g_str})")
    print(f"\nSummary across {len(reports)} audited frameworks: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
