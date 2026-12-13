#!/usr/bin/env python3
"""CLI entrypoint: python -m wm_evalcard <audit_json_or_manifest>."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .auditor import audit_evaluator_record


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m wm_evalcard <records.json> [out.json]")
        sys.exit(2)
    records = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    reports = [audit_evaluator_record(r).to_dict() for r in records]
    certified = sum(1 for r in reports if r["overall_verdict"] == "CERTIFIED")
    print(f"WM-EvalCard Audit Summary: {len(reports)} suites | CERTIFIED: {certified}/{len(reports)}")
    for r in reports:
        g_str = " | ".join(f"{g['gate'].split('_')[0]}:{g['status'][0]}({g['metric']})" for g in r["gates"])
        print(f"  [{r['overall_verdict']:13s}] {r['suite_name']:22s} ({r['arxiv_id']}): {g_str}")
    if len(sys.argv) >= 3:
        Path(sys.argv[2]).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
