#!/usr/bin/env python3
"""
Auto-Research Repository Hygiene Linter (SAC v3.0)
一键校验四项硬卫生指标：
  1) 3 篇 L5 只读封版 PDF SHA-256 逐字节一致；
  2) 四份核心台账/分类文件 (master_idea_ledger.json, MASTER_IDEA_LEDGER.md,
     IDEA_TAXONOMY_AND_AUDIT_INDEX.md, dashboard/idea_tags.json) 全部条目 ID
     100% 一致，且严禁出现未入 sealed_vault 的 L5；
  3) 全仓 results*/*.json 零 UTF-8/UTF-16 BOM 且均为合法 JSON；
  4) 所有已封版旧过程稿与 L0/L2 阶段摘要顶部第 1 行均含 SAC 状态/权威指引帽，
     且核心台账与总控文档零违禁夸大词。
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CAPPED_FILES = [
    # 已封版外层旧口径过程稿
    "ideas/idea02_adartc/SUMMARY.md",
    "ideas/idea02_adartc/ICML2027_OUTLINE.md",
    "ideas/idea06_flow_tts/manuscript_neurips2027/SUBMISSION_AUDIT_AND_REBUTTAL.md",
    "experiments/bench01_rank_inversion_dafc/results/summary_partA_robodojo.md",
    "experiments/bench01_rank_inversion_dafc/results/summary_partB_libero_dafc.md",
    "experiments/bench01_rank_inversion_dafc/results/summary_stage2_five_bench.md",
    # L0/L2 止损与熔断暂停摘要
    "ideas/idea01_adavfg/SUMMARY.md",
    "ideas/idea03_tvscp/SUMMARY.md",
    "experiments/exp01_restoring_field_blindspot/results/summary.md",
    "experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3_sensitivity.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_3seeds.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_5seeds.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_d100_3seeds.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_d50_3seeds.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_h1_3seeds.md",
    "experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3b_h1_5seeds.md",
    "experiments/exp02_latent_bottleneck_collapse/results/summary.md",
    "experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md",
    "experiments/exp02_latent_bottleneck_collapse/results_stage3/summary_stage3.md",
]

CAP_MARKERS = (
    "SAC 权威版本指引",
    "SAC 法医止损声明",
    "SAC 法医审计声明",
    "SAC 审计状态声明",
    "SAC 终局止损声明",
    "已证伪",
    "止损",
)

CORE_DOCS_NO_OVERCLAIM = [
    "docs/MASTER_IDEA_LEDGER.md",
    "docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md",
    "docs/FOUR_TRACKS_DASHBOARD.md",
]


def check_sealed_vault(ledger: dict) -> list[str]:
    errs = []
    vault = ledger.get("sealed_vault", [])
    if len(vault) != 3:
        errs.append(f"[Check 1] Expected exactly 3 sealed_vault entries, found {len(vault)}")
    for v in vault:
        fp = ROOT / v["pdf_path"]
        if not fp.exists():
            errs.append(f"[Check 1] Missing sealed PDF: {v['pdf_path']}")
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != v["sha256"]:
            errs.append(f"[Check 1] SHA-256 mismatch for {v['id']}: {actual} != {v['sha256']}")
    return errs


def check_four_way_consistency(ledger: dict) -> list[str]:
    errs = []
    ledger_ids = [x["id"] for x in ledger["ideas"]]
    ledger_set = set(ledger_ids)
    if len(ledger_ids) != len(ledger_set):
        errs.append("[Check 2] Duplicate IDs in master_idea_ledger.json")

    vault_ids = {v["id"] for v in ledger.get("sealed_vault", [])}
    l5_ids = {x["id"] for x in ledger["ideas"] if str(x.get("evidence_level", "")).upper().startswith("L5")}
    if l5_ids != vault_ids:
        errs.append(f"[Check 2] L5 IDs in ledger {sorted(l5_ids)} != sealed_vault {sorted(vault_ids)}")

    # Check dashboard/idea_tags.json
    tags_path = ROOT / "dashboard" / "idea_tags.json"
    tags = json.loads(tags_path.read_text(encoding="utf-8"))
    tag_set = set(tags.get("assignments", {}).keys())
    if tag_set != ledger_set:
        errs.append(
            f"[Check 2] idea_tags.json mismatch: missing={sorted(ledger_set - tag_set)}, extra={sorted(tag_set - ledger_set)}"
        )
    tag_l5 = {k for k, v in tags.get("assignments", {}).items() if str(v.get("evidence_tier", "")).upper() == "L5"}
    if tag_l5 != vault_ids:
        errs.append(f"[Check 2] L5 IDs in idea_tags.json {sorted(tag_l5)} != sealed_vault {sorted(vault_ids)}")

    # Check docs/MASTER_IDEA_LEDGER.md table IDs
    md_ledger = (ROOT / "docs" / "MASTER_IDEA_LEDGER.md").read_text(encoding="utf-8")
    md_ledger_ids = set(re.findall(r"^\|\s*`L[0-5][^`]*`\s*\|\s*\*\*`([A-Z0-9-]+)`\*\*\s*\|", md_ledger, re.M))
    if md_ledger_ids != ledger_set:
        errs.append(
            f"[Check 2] MASTER_IDEA_LEDGER.md mismatch: missing={sorted(ledger_set - md_ledger_ids)}, extra={sorted(md_ledger_ids - ledger_set)}"
        )

    # Check docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md contains all IDs in Section 2 table
    md_tax = (ROOT / "docs" / "IDEA_TAXONOMY_AND_AUDIT_INDEX.md").read_text(encoding="utf-8")
    sec2 = md_tax.split("## 二、", 1)[-1].split("## 三、", 1)[0] if "## 二、" in md_tax else md_tax
    tax_ids = set(re.findall(r"`((?:VLA|VAL|WILD|REF|BENCH|RUA|FRONTIER|W2|CA|BD)-[0-9]+)`", sec2))
    # Also expand compact ranges if any; here we render explicit IDs
    if tax_ids != ledger_set:
        errs.append(
            f"[Check 2] IDEA_TAXONOMY_AND_AUDIT_INDEX.md Sec.2 mismatch: missing={sorted(ledger_set - tax_ids)}, extra={sorted(tax_ids - ledger_set)}"
        )
    return errs


def check_results_json_no_bom() -> list[str]:
    errs = []
    checked = 0
    for p in ROOT.rglob("*.json"):
        rel = p.relative_to(ROOT).as_posix()
        if any(part.startswith(".git") or part in ("node_modules", "__pycache__") for part in p.parts):
            continue
        if "/results" not in f"/{rel}" and not rel.startswith("docs/ideas/") and not rel.startswith("dashboard/"):
            continue
        raw = p.read_bytes()
        checked += 1
        if raw.startswith(b"\xef\xbb\xbf"):
            errs.append(f"[Check 3] UTF-8 BOM found: {rel}")
        elif raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
            errs.append(f"[Check 3] UTF-16 BOM found: {rel}")
        else:
            try:
                json.loads(raw.decode("utf-8"))
            except Exception as e:
                errs.append(f"[Check 3] Invalid UTF-8 JSON ({e}): {rel}")
    return errs, checked


def check_banners_and_overclaims(ledger: dict) -> list[str]:
    errs = []
    for rel in REQUIRED_CAPPED_FILES:
        fp = ROOT / rel
        if not fp.exists():
            errs.append(f"[Check 4] Expected summary file missing: {rel}")
            continue
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        first = lines[0] if lines else ""
        if not first.lstrip().startswith(">") or not any(m in first for m in CAP_MARKERS):
            errs.append(f"[Check 4] Missing SAC status/authority banner on line 1: {rel}")

    banned = ledger.get("governance_policy", {}).get("banned_overclaim_terms", [])
    for rel in CORE_DOCS_NO_OVERCLAIM:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for b in banned:
            if b in txt:
                errs.append(f"[Check 4] Banned overclaim term '{b}' found in {rel}")
    return errs


def main() -> int:
    ledger = json.loads((ROOT / "docs" / "ideas" / "master_idea_ledger.json").read_text(encoding="utf-8"))
    errors = []
    errors.extend(check_sealed_vault(ledger))
    errors.extend(check_four_way_consistency(ledger))
    bom_errs, json_count = check_results_json_no_bom()
    errors.extend(bom_errs)
    errors.extend(check_banners_and_overclaims(ledger))

    if errors:
        print(f"LINT_FAIL ({len(errors)} error(s)):")
        for e in errors:
            print("  -", e)
        return 1

    print(
        f"LINT_PASS | sealed_vault=3/3 SHA-256 OK | four_way_ledger={len(ledger['ideas'])} IDs synced | "
        f"json_no_bom={json_count} files OK | banners={len(REQUIRED_CAPPED_FILES)} OK | overclaim=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
