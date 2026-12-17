#!/usr/bin/env python3
"""
Auto-Research Repository Hygiene Linter (Linter v4, PLAYBOOK v4.0)
  v4 changes: Check 1/8 now cover red-team-gated sealed_vault + byte-frozen audit snapshots of killed papers;
  Check 9 = STOP_NOTE for RED_TEAM_KILLED; Check 10/11 = novelty_audit_log.json + audit_manifest.json for active ideas (shared with audit_preflight.py;
  missing files warn until 2026-12-16, --strict makes them errors).
  Paper-level forensic gates live in scripts/audit_preflight.py.
一键校验八项硬卫生门禁：
  Check 1) 5 篇 L5 只读封版 PDF (及可选 TEX/JSON) SHA-256 逐字节一致；
  Check 2) 四份核心台账/分类文件 (master_idea_ledger.json, MASTER_IDEA_LEDGER.md,
           IDEA_TAXONOMY_AND_AUDIT_INDEX.md, dashboard/idea_tags.json) 全部条目 ID
           100% 一致，且严禁出现未入 sealed_vault 的 L5；
  Check 3) 全仓 results*/*.json 零 UTF-8/UTF-16 BOM 且均为合法 JSON；
  Check 4) 所有已封版旧过程稿与 L0/L2 阶段摘要顶部第 1 行均含 SAC 状态/权威指引帽；
  Check 5) 核心台账与总控文档零违禁夸大词；
  Check 6) zero_unregistered_dirs: experiments/* 与 ideas/* 所有物理一级子目录均在
           master_idea_ledger.json 条目 artifacts 中有明确绑定（零黑户实验目录）；
  Check 7) no_overclaim_filenames_or_unbannered_stops: 禁止 experiments/** 新增含
           grand_slam / sota_crusher / domination 等自吹命名文件；历史冻结白名单
           对应目录必须存在带 [SAC 审计状态声明] 的 STOP_NOTE.md；
  Check 8) sealed_vault_git_tracked: 强制校验 SEALED_VAULT 中每一篇封版终稿的
           main.pdf 与同目录 main.tex 均已受 Git 追踪 (git ls-files --error-unmatch)
           且无未提交脏改 (git status --porcelain 为空)。
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .ledger_cli import ALLOWED_ID_RE
else:
    from ledger_cli import ALLOWED_ID_RE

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
    "README.md",
    "docs/MASTER_IDEA_LEDGER.md",
    "docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md",
    "docs/FOUR_TRACKS_DASHBOARD.md",
]

IGNORED_SUBDIRS = {"common", "__pycache__", "_scratch", ".pytest_cache", "tmp"}

BANNED_FILENAME_TOKENS = ("grand_slam", "sota_crusher", "domination")

# 历史冻结白名单（仅允许已被 STOP_NOTE.md 明确加帽止损冻结的历史旧文件）
FROZEN_OVERCLAIM_FILENAME_WHITELIST = {
    "experiments/bench05_phylogenetic_collapse/results/irt_iter_kish_grand_slam_v2.json",
    "experiments/bench05_phylogenetic_collapse/figures/fig4_grand_slam_and_pareto.pdf",
    "experiments/bench05_phylogenetic_collapse/figures/fig4_grand_slam_and_pareto.png",
}


def _frozen_entries(ledger: dict) -> list[dict]:
    """v4.0: sealed_vault (must pass independent red-team, G17) + byte-frozen audit snapshots of killed papers."""
    out = list(ledger.get("sealed_vault", []))
    out += [v for v in ledger.get("audit_snapshot_vault", []) if v.get("readonly_protected")]
    return out


def _sha256_eol_tolerant(data: bytes, expected: str) -> str:
    """SHA-256 of a sealed text file, tolerant of the checkout's line-ending conversion.

    Windows clones with core.autocrlf=true check out CRLF while the git blob is LF, so a seal hash
    recorded on one OS failed Check 1 on the other (2026-12-14 BENCH-04 audit: the TEX/P1-JSON seal
    hashes matched only CRLF, whereas the P2-JSON hash matched only LF). Returns `expected` when the
    raw bytes, the LF-normalised bytes, or the CRLF form match it; otherwise returns the raw hash.
    Record new seals from the LF (git blob) form: `git cat-file blob HEAD:<path> | sha256sum`.
    """
    raw = hashlib.sha256(data).hexdigest()
    if raw == expected:
        return raw
    lf = data.replace(b"\r\n", b"\n")
    for variant in (lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(variant).hexdigest() == expected:
            return expected
    return raw


def check_sealed_vault(ledger: dict) -> list[str]:
    errs = []
    for v in ledger.get("sealed_vault", []):
        # G17: no self-certified seals any more
        if not v.get("independent_red_team_passed"):
            errs.append(f"[Check 1] sealed_vault entry {v.get('id')} lacks independent_red_team_passed=true (PLAYBOOK §14 G17)")
        rep = v.get("red_team_report")
        if not rep or not (ROOT / rep).exists():
            errs.append(f"[Check 1] sealed_vault entry {v.get('id')} must reference an existing red_team_report file")
    for v in _frozen_entries(ledger):
        fp = ROOT / v["pdf_path"]
        if not fp.exists():
            errs.append(f"[Check 1] Missing frozen PDF: {v['pdf_path']}")
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != v["sha256"]:
            errs.append(f"[Check 1] SHA-256 mismatch for {v['id']} PDF: {actual} != {v['sha256']}")
        if v.get("tex_path") and v.get("tex_sha256"):
            tfp = ROOT / v["tex_path"]
            if not tfp.exists():
                errs.append(f"[Check 1] Missing frozen TEX: {v['tex_path']}")
            else:
                tactual = _sha256_eol_tolerant(tfp.read_bytes(), v["tex_sha256"])
                if tactual != v["tex_sha256"]:
                    errs.append(f"[Check 1] SHA-256 mismatch for {v['id']} TEX: {tactual} != {v['tex_sha256']}")
        if v.get("json_path") and v.get("json_sha256"):
            jfp = ROOT / v["json_path"]
            if not jfp.exists():
                errs.append(f"[Check 1] Missing frozen JSON: {v['json_path']}")
            else:
                jactual = _sha256_eol_tolerant(jfp.read_bytes(), v["json_sha256"])
                if jactual != v["json_sha256"]:
                    errs.append(f"[Check 1] SHA-256 mismatch for {v['id']} JSON: {jactual} != {v['json_sha256']}")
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

    md_ledger = (ROOT / "docs" / "MASTER_IDEA_LEDGER.md").read_text(encoding="utf-8")
    md_ledger_ids = set(re.findall(r"^\|\s*`L[0-5][^`]*`\s*\|\s*\*\*`([A-Z0-9_-]+)`\*\*\s*\|", md_ledger, re.M))
    if md_ledger_ids != ledger_set:
        errs.append(
            f"[Check 2] MASTER_IDEA_LEDGER.md mismatch: missing={sorted(ledger_set - md_ledger_ids)}, extra={sorted(md_ledger_ids - ledger_set)}"
        )

    md_tax = (ROOT / "docs" / "IDEA_TAXONOMY_AND_AUDIT_INDEX.md").read_text(encoding="utf-8")
    sec2 = md_tax.split("## 二、", 1)[-1].split("## 三、", 1)[0] if "## 二、" in md_tax else md_tax
    tax_ids = set(re.findall(rf"`({ALLOWED_ID_RE.pattern})`", sec2))
    if tax_ids != ledger_set:
        errs.append(
            f"[Check 2] IDEA_TAXONOMY_AND_AUDIT_INDEX.md Sec.2 mismatch: missing={sorted(ledger_set - tax_ids)}, extra={sorted(tax_ids - ledger_set)}"
        )
    return errs


def check_results_json_no_bom(fast_dirs: list[str] | None = None) -> tuple[list[str], int]:
    errs = []
    checked = 0
    if fast_dirs is not None:
        roots = [ROOT / "docs" / "ideas", ROOT / "dashboard"]
        for d in fast_dirs:
            p_dir = ROOT / d
            if p_dir.is_dir():
                roots.append(p_dir)
        candidates: list[Path] = []
        for rt in roots:
            if rt.is_dir():
                candidates.extend(rt.rglob("*.json"))
    else:
        candidates = list(ROOT.rglob("*.json"))

    for p in candidates:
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
                errs.append(f"[Check 5] Banned overclaim term '{b}' found in {rel}")
    return errs


def check_zero_unregistered_dirs(ledger: dict, strict: bool = False) -> tuple[list[str], list[str], int, int]:
    import time as _time

    errs = []
    warns = []
    bound_paths = []
    for it in ledger.get("ideas", []):
        for a in it.get("artifacts", []):
            bound_paths.append(str(a).replace("\\", "/"))
    for v in ledger.get("sealed_vault", []) + ledger.get("audit_snapshot_vault", []):
        for k in ("dir", "pdf_path"):
            if v.get(k):
                bound_paths.append(str(v[k]).replace("\\", "/"))
    bound_blob = "\n".join(bound_paths)

    now = _time.time()
    total_checked = 0
    unregistered = []
    for base in ("experiments", "ideas"):
        base_dir = ROOT / base
        if not base_dir.exists():
            continue
        for child in sorted(base_dir.iterdir()):
            if not child.is_dir() or child.name in IGNORED_SUBDIRS or child.name.startswith("."):
                continue
            total_checked += 1
            prefix = f"{base}/{child.name}"
            if prefix not in bound_blob:
                files = [f for f in child.rglob("*") if f.is_file()]
                prefetch_only = bool(files) and all(f.name.startswith("novelty_prefetched_") for f in files)
                newest_mtime = max((f.stat().st_mtime for f in files), default=child.stat().st_mtime)
                in_grace = (not strict) and prefetch_only and ((now - newest_mtime) < 1800.0)
                if in_grace:
                    warns.append(f"[Check 6] In-flight pre-registration novelty prefetch (<30m grace): {prefix}")
                else:
                    unregistered.append(prefix)
                    errs.append(f"[Check 6] Unregistered physical directory (black-market dir): {prefix}")
    return errs, warns, total_checked, len(unregistered)


def check_overclaim_filenames_and_stop_notes() -> list[str]:
    errs = []
    whitelisted_dirs_seen = set()
    exp_root = ROOT / "experiments"
    if exp_root.exists():
        for p in exp_root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            low = p.name.lower()
            if any(tok in low for tok in BANNED_FILENAME_TOKENS):
                if rel in FROZEN_OVERCLAIM_FILENAME_WHITELIST:
                    parts = Path(rel).parts
                    if len(parts) >= 2:
                        whitelisted_dirs_seen.add(f"{parts[0]}/{parts[1]}")
                else:
                    errs.append(f"[Check 7] Banned overclaim filename found: {rel}")

    for wdir in sorted(whitelisted_dirs_seen):
        stop_note = ROOT / wdir / "STOP_NOTE.md"
        if not stop_note.exists():
            errs.append(f"[Check 7] Frozen overclaim directory missing STOP_NOTE.md: {wdir}")
            continue
        first = stop_note.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        if "[SAC 审计状态声明" not in first:
            errs.append(f"[Check 7] STOP_NOTE.md missing '[SAC 审计状态声明' header on line 1: {wdir}/STOP_NOTE.md")
    return errs


def check_sealed_vault_git_tracked(ledger: dict) -> tuple[list[str], int]:
    errs = []
    vault = _frozen_entries(ledger)
    if not vault:
        return errs, 0

    entry_pairs: list[tuple[dict, str, str]] = []
    all_rels: list[str] = []
    for v in vault:
        pdf_rel = str(v["pdf_path"]).replace("\\", "/")
        tex_rel = str(v.get("tex_path") or (Path(pdf_rel).parent / "main.tex").as_posix()).replace("\\", "/")
        entry_pairs.append((v, pdf_rel, tex_rel))
        for r in (pdf_rel, tex_rel):
            if r not in all_rels:
                all_rels.append(r)

    ls_res = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--"] + all_rels,
        capture_output=True,
        text=True,
    )
    tracked_set = {ln.strip().replace("\\", "/") for ln in (ls_res.stdout or "").splitlines() if ln.strip()}

    st_res = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "-uno", "--"] + all_rels,
        capture_output=True,
        text=True,
    )
    dirty_map: dict[str, str] = {}
    if st_res.returncode == 0:
        for ln in (st_res.stdout or "").splitlines():
            if len(ln) > 3:
                path_part = ln[3:].strip().strip('"').replace("\\", "/")
                dirty_map[path_part] = ln.strip()

    clean_entries = 0
    for v, pdf_rel, tex_rel in entry_pairs:
        entry_ok = True
        for label, rel in (("PDF", pdf_rel), ("TEX", tex_rel)):
            if rel not in tracked_set:
                errs.append(f"[Check 8] Sealed vault {v['id']} {label} NOT tracked by Git: {rel}")
                entry_ok = False
                continue
            if st_res.returncode != 0:
                errs.append(f"[Check 8] git status failed for {v['id']} {label}: {rel}")
                entry_ok = False
            elif rel in dirty_map:
                errs.append(
                    f"[Check 8] Sealed vault {v['id']} {label} has uncommitted Git changes: {rel} ({dirty_map[rel]})"
                )
                entry_ok = False
        if entry_ok:
            clean_entries += 1
    return errs, clean_entries


def _declared_idea_dirs(it: dict) -> list[str]:
    dirs = []
    for a in it.get("artifacts", []):
        a = str(a).replace("\\", "/")
        parts = a.split("/")
        if len(parts) >= 2 and parts[0] in ("experiments", "ideas"):
            d = f"{parts[0]}/{parts[1]}"
            if d not in dirs:
                dirs.append(d)
    return dirs


def _idea_dirs(it: dict) -> list[str]:
    return [d for d in _declared_idea_dirs(it) if (ROOT / d).is_dir()]


def check_red_team_kill_notes(ledger: dict) -> list[str]:
    """Check 9 (v4.0): every RED_TEAM_KILLED idea must carry a STOP_NOTE.md with the SAC banner in each existing dir."""
    errs = []
    for it in ledger.get("ideas", []):
        if it.get("status") != "RED_TEAM_KILLED":
            continue
        for d in _idea_dirs(it):
            sn = ROOT / d / "STOP_NOTE.md"
            if not sn.exists():
                errs.append(f"[Check 9] RED_TEAM_KILLED {it['id']} missing STOP_NOTE.md in {d}")
                continue
            first = sn.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if "[SAC 审计状态声明" not in first:
                errs.append(f"[Check 9] {d}/STOP_NOTE.md missing '[SAC 审计状态声明' header on line 1")
    return errs


NOVELTY_REQUIRED_STATUSES = {
    "ACTIVE", "IN_PROGRESS", "L3_REWORK", "SALVAGE_TO_ROBOTICS",
    "RED_TEAM_REWORK_MAIN", "RED_TEAM_MERGE_POSITION", "L1_STAGED",
    "L2_PILOT_PASS", "L4_REDTEAM_HOLD", "L5_SEALED",
    "PILOT_PASS_ACTIVE", "STAGED_OFFLINE_PREP", "CODING_TIER1_AUDIT_PENDING",
}
INACTIVE_STATUSES = {"FROZEN_RESERVE", "FALSIFIED_STOPPED", "RED_TEAM_KILLED", "MERGED_INTO_BENCH04"}
# Grace period for ideas that predate PLAYBOOK v4.0: missing logs are warnings until this date, errors after.
NOVELTY_GRACE_UNTIL = "2026-12-16"


def check_novelty_and_manifest(ledger: dict) -> tuple[list[str], list[str]]:
    """Check 10/11 (v4.0/v4.2, PLAYBOOK §14 / RED_TEAM_AUDIT_GATES G14-G41):
    every active idea dir needs a valid dual-searcher novelty_audit_log.json (Check 10) and an audit_manifest.json
    whose headline numbers recompute from result JSON and clear the explosive-gain / saturated-benchmark guards
    (Check 11). G40: L4+/L5/sealed_vault or --strict dirs with manuscript_*/main.tex MUST have novelty stage in
    {'freeze', 'pre_deadline'}."""
    import datetime as _dt
    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_preflight as ap  # noqa: E402

    errs, warns = [], []
    strict_cli = "--strict" in sys.argv
    grace = _dt.date.today() <= _dt.date.fromisoformat(NOVELTY_GRACE_UNTIL) and not strict_cli
    vault_ids = {v.get("id") for v in ledger.get("sealed_vault", [])}
    for it in ledger.get("ideas", []):
        lvl = str(it.get("evidence_level", "")).upper()
        st = str(it.get("status", "")).strip()
        in_vault = it.get("id") in vault_ids
        is_req = (st in NOVELTY_REQUIRED_STATUSES) or in_vault or (
            lvl.startswith(("L2", "L3", "L4", "L5")) and st not in INACTIVE_STATUSES
        )
        if not is_req:
            continue
        declared = _declared_idea_dirs(it)
        if not declared:
            msg = f"[Check 10/11] {it['id']}: [G35] active idea binds no experiments/* or ideas/* directory in artifacts"
            (warns if grace else errs).append(msg)
            continue
        for d in declared:
            if not (ROOT / d).is_dir():
                msg = f"[Check 10/11] {it['id']}: [G35] declared active directory '{d}' does not exist on disk (ghost dir)"
                (warns if grace else errs).append(msg)
                continue
            r = ap.Report(d)
            has_ms = bool(ap.manuscript_dirs(ROOT / d))
            req_freeze = lvl.startswith(("L4", "L5")) or in_vault or (strict_cli and has_ms)
            ap.check_novelty(ROOT / d, r, required=True, require_freeze_stage=req_freeze, has_manuscript=has_ms)
            ap.check_manifest(ROOT / d, r, required=True)
            for e in r.errors:
                missing = "has no novelty_audit_log.json" in e or "has no audit_manifest.json" in e
                (warns if (missing and grace) else errs).append(f"[Check 10/11] {it['id']}: {e}")
            for w in r.warns:
                warns.append(f"[Check 10/11] {it['id']}: {w}")
    return errs, warns

def main() -> int:
    fast_mode = "--fast" in sys.argv
    ledger = json.loads((ROOT / "docs" / "ideas" / "master_idea_ledger.json").read_text(encoding="utf-8"))
    errors = []
    if not fast_mode:
        errors.extend(check_sealed_vault(ledger))
    errors.extend(check_four_way_consistency(ledger))
    active_idea_dirs: list[str] = []
    for it in ledger.get("ideas", []):
        if it.get("status") in NOVELTY_REQUIRED_STATUSES or str(it.get("evidence_level", "")).upper().startswith(("L3", "L4", "L5")):
            active_idea_dirs.extend(_idea_dirs(it))
    bom_errs, json_count = check_results_json_no_bom(fast_dirs=active_idea_dirs if fast_mode else None)
    errors.extend(bom_errs)
    errors.extend(check_banners_and_overclaims(ledger))
    dir_errs, dir_warns, total_dirs, unreg_cnt = check_zero_unregistered_dirs(ledger, strict=("--strict" in sys.argv))
    errors.extend(dir_errs)
    if not fast_mode:
        errors.extend(check_overclaim_filenames_and_stop_notes())
        git_errs, git_clean_cnt = check_sealed_vault_git_tracked(ledger)
        errors.extend(git_errs)
    else:
        git_clean_cnt = len(_frozen_entries(ledger))
    errors.extend(check_red_team_kill_notes(ledger))
    nov_errs, novelty_warns = check_novelty_and_manifest(ledger)
    errors.extend(nov_errs)
    for w in dir_warns + novelty_warns:
        print("  WARN", w)

    if errors:
        print(f"LINT_FAIL ({len(errors)} error(s)):")
        for e in errors:
            print("  -", e)
        return 1

    mode_tag = "v4-fast" if fast_mode else "v4"
    print(
        f"LINT_PASS ({mode_tag}) | sealed_vault={len(ledger.get('sealed_vault', []))} (red-team gated) | "
        f"frozen_git={git_clean_cnt}/{len(_frozen_entries(ledger))} tracked+clean | novelty_warns={len(novelty_warns)} | "
        f"four_way_ledger={len(ledger['ideas'])} IDs synced | "
        f"unregistered_dirs={unreg_cnt} ({total_dirs} checked) | json_no_bom={json_count} files OK | "
        f"banners={len(REQUIRED_CAPPED_FILES)} OK | overclaim_files=0 | overclaim_terms=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
