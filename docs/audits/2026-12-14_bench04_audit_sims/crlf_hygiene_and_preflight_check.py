#!/usr/bin/env python3
"""Cross-platform LF/CRLF SHA-256 vault verification and audit_preflight pdftotext silent-exception check.

Reproduces:
1. LF vs CRLF SHA-256 hashes of `main.tex` and `position_gateP1_unified_audit.json` against `sealed_vault` in `master_idea_ledger.json`.
2. `verify_manuscript_numbers.py` execution (21/21 checks).
3. `audit_preflight.py` behavior when `pdftotext` is present on PATH (Linux g1 -> 0 ERROR / 1 WARN) vs when `pdftotext` is absent from PATH (simulating Windows without poppler -> false-positive G13 ERROR due to `except Exception: return ""` in `sh()`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[3]
BENCH_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (REPO_DIR / "experiments" / "bench04_wm_evaluator_audit")

print("=== 1. LF vs CRLF SHA-256 VERIFICATION AGAINST SEALED_VAULT ===")
for rel in [
    "manuscript_icml2027_position/main.pdf",
    "manuscript_icml2027_position/main.tex",
    "results/position_gateP1_unified_audit.json",
    "results/position_gateP2_confounder_free_ppi.json",
    "data_public/public_proxy_panels.json",
]:
    raw = (BENCH_DIR / rel).read_bytes()
    sha_lf = hashlib.sha256(raw).hexdigest()
    if rel.endswith(".pdf"):
        print(f"  {rel:48s}: binary SHA-256 = {sha_lf}")
    else:
        lf_norm = raw.replace(b"\r\n", b"\n")
        crlf_norm = lf_norm.replace(b"\n", b"\r\n")
        print(
            f"  {rel:48s}: LF = {hashlib.sha256(lf_norm).hexdigest()[:16]}... | "
            f"CRLF = {hashlib.sha256(crlf_norm).hexdigest()[:16]}..."
        )

ledger_raw = subprocess.check_output(
    ["git", "-C", str(REPO_DIR), "show", "origin/main:docs/ideas/master_idea_ledger.json"],
    text=True,
)
ledger = json.loads(ledger_raw)
print("\n  origin/main master_idea_ledger.json sealed_vault[0]:")
for k in ("id", "merged_with", "venue", "sealed_date", "sha256", "tex_sha256", "json_sha256", "p_accept_prob", "p_accept_1shot"):
    print(f"    {k:16s}: {ledger['sealed_vault'][0].get(k)}")

print("\n=== 2. RUN verify_manuscript_numbers.py ===")
out_verify = subprocess.check_output([sys.executable, str(BENCH_DIR / "verify_manuscript_numbers.py")], text=True)
print("  " + out_verify.strip())

print("\n=== 3. REPRODUCE HISTORICAL origin/main@b85adac audit_preflight.py pdftotext DISCREPANCY ===")
preflight_code = subprocess.check_output(
    ["git", "-C", str(REPO_DIR), "show", "b85adac:scripts/audit_preflight.py"],
    text=True,
)
with tempfile.TemporaryDirectory() as td:
    tmp_repo = Path(td) / "repo"
    (tmp_repo / "scripts").mkdir(parents=True)
    (tmp_repo / "experiments").mkdir(parents=True)
    (tmp_repo / "experiments" / "bench04_wm_evaluator_audit").symlink_to(BENCH_DIR)
    tmp_preflight = tmp_repo / "scripts" / "audit_preflight.py"
    tmp_preflight.write_text(preflight_code, encoding="utf-8")

    out_with = subprocess.run(
        [sys.executable, str(tmp_preflight), "experiments/bench04_wm_evaluator_audit"],
        cwd=str(tmp_repo),
        capture_output=True,
        text=True,
    )
    print(f"  [A] Historical preflight WITH pdftotext on PATH (exit_code={out_with.returncode}):")
    for ln in out_with.stdout.strip().splitlines():
        print("    " + ln)

    empty_bin = Path(td) / "empty_bin"
    empty_bin.mkdir()
    env_no_pdf = dict(os.environ)
    env_no_pdf["PATH"] = str(empty_bin)
    out_without = subprocess.run(
        [sys.executable, str(tmp_preflight), "experiments/bench04_wm_evaluator_audit"],
        cwd=str(tmp_repo),
        capture_output=True,
        text=True,
        env=env_no_pdf,
    )
    print(f"  [B] Historical preflight WITHOUT pdftotext on PATH (exit_code={out_without.returncode}):")
    for ln in out_without.stdout.strip().splitlines():
        print("    " + ln)
