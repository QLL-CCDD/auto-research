#!/usr/bin/env python3
"""
run_paper_writing_bridge.py — Bridge between auto-research v4.2 (L3->L5 writing & G1-G41 gates)
and the Solved-paper-writing structured LaTeX first-drafting plugin.

Capabilities:
  1. `status`          : Verify isolated `.venv`, TeX toolchain (pdflatex/bibtex/pdftoppm), templates,
                         and available local subscription CLIs / BYOK env vars.
  2. `list-templates`  : List available venue.yaml templates in Solved-paper-writing.
  3. `prepare`         : Initialize `experiments/<dir>/manuscript_<venue>/` (or standalone workspace),
                         assemble grounded `materials/source_summary.md` from `audit_manifest.json`,
                         `results/*.json`, `novelty_audit_log.json`, and `SUMMARY.md` (stripping local
                         paths), and pre-populate verified references from `novelty_audit_log.json`.
  4. `write`           : Run the 5-stage Solved-paper-writing pipeline (Outline -> Citations -> Figures
                         -> Parallel Section Drafts -> Sandboxed Compile & Conformance) under strict
                         authorization (`--authorize-write` or `AUTO_RESEARCH_MODE=write`), defaulting
                         to `preview_mode=False` (zero fabricated placeholder plots for real data),
                         followed by `audit_preflight.check_manuscript` (G13/G41).
  5. `compile`         : Run sandboxed `pdflatex -no-shell-escape` + `bibtex` + 150 DPI `pdftoppm`,
                         Solved-paper-writing conformance check, and auto-research G13/G41 audit.
  6. `verify-cites`    : Query OpenAlex / CrossRef / arXiv (with automatic Windows proxy inheritance)
                         and merge deduplicated verified BibTeX entries into `references.bib`.
  7. `export-zip`      : Export a clean Overleaf-ready `.zip` bundle.
  8. `import-template` : Import a new venue template from a PDF or LaTeX archive.
  9. `download-assets` : Download optional SVG icon / layout / plotting recipe pack.
 10. `serve`           : Launch the interactive Solved-paper-writing Web Studio (default port 8816).
 11. live-driver mode  : When invoked with no CLI args by `research_consumer.py write-selected
                         --live-driver scripts/run_paper_writing_bridge.py` (`AUTO_RESEARCH_MODE=write`),
                         reads the authorized write request JSON from stdin and returns a valid receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOLVED_ROOT = ROOT.parent / "Solved-paper-writing"

_LOCAL_PATH_RX = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|workspace|root|home|data)[^\s\"'`<>|]*|/(?:workspace|root|home|Users)/[^\s\"'`<>|]*)",
    re.IGNORECASE,
)


def find_solved_root() -> Path:
    env_root = os.environ.get("PAPER_WRITING_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.is_dir():
            return p
    return DEFAULT_SOLVED_ROOT.resolve()


def find_venv_python(solved_root: Path | None = None) -> Path:
    env_py = os.environ.get("PAPER_WRITING_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return Path(env_py)
    sr = solved_root or find_solved_root()
    for cand in (
        sr / ".venv" / "Scripts" / "python.exe",
        sr / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Solved-paper-writing .venv Python not found under {sr / '.venv'}. "
        f"Install with: python -m venv {sr / '.venv'} && {sr / '.venv' / 'Scripts' / 'pip'} install -e \"{sr}[all,dev]\""
    )


def find_paper_writing_exe(solved_root: Path | None = None) -> Path:
    env_bin = os.environ.get("PAPER_WRITING_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    sr = solved_root or find_solved_root()
    for cand in (
        sr / ".venv" / "Scripts" / "paper-writing.exe",
        sr / ".venv" / "bin" / "paper-writing",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"paper-writing CLI not found under {sr / '.venv'}. "
        f"Install Solved-paper-writing inside {sr / '.venv'} first."
    )


def apply_windows_proxy_env(env: dict[str, str]) -> None:
    if env.get("HTTPS_PROXY") or os.name != "nt":
        return
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
            if enabled and server:
                url = server if str(server).startswith("http") else f"http://{server}"
                env.setdefault("HTTPS_PROXY", url)
                env.setdefault("HTTP_PROXY", url)
    except Exception:
        pass


def build_plugin_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    apply_windows_proxy_env(env)
    sr = find_solved_root()
    env.setdefault("PAPER_TEMPLATES_DIR", str(sr / "templates"))
    if extra:
        for k, v in extra.items():
            if v is not None:
                env[k] = str(v)
    return env


def require_write_authorization(authorize_write: str | None) -> None:
    """Enforce auto-research RESULT_REVIEW.md write authorization lock."""
    mode = os.environ.get("AUTO_RESEARCH_MODE", "").strip().lower()
    if mode in ("explore", "survey", "review"):
        raise PermissionError(
            f"Refusing to run manuscript writing inside AUTO_RESEARCH_MODE={mode!r}. "
            "Per docs/RESULT_REVIEW.md, automatic exploration/review must stop at the Result Card; "
            "writing requires explicit user authorization (`write-selected` or `--authorize-write`)."
        )
    if mode == "write":
        return
    if not (authorize_write or "").strip():
        raise PermissionError(
            "Explicit write authorization is required (`--authorize-write <reason_or_token>` or "
            "AUTO_RESEARCH_MODE=write via `research_consumer.py write-selected`)."
        )


def resolve_venue_template_id(requested_venue: str, solved_root: Path) -> tuple[str, str | None]:
    """Map requested venue (e.g. icml2027) to an installed Solved-paper-writing template ID."""
    req = (requested_venue or "icml2026").strip().lower()
    tpl_dir = solved_root / "templates"
    if (tpl_dir / req / "venue.yaml").is_file():
        return req, None
    # Fallback mapping for target-year ICML when only icml2026 ships out of the box
    if req.startswith("icml") and (tpl_dir / "icml2026" / "venue.yaml").is_file():
        return (
            "icml2026",
            f"Requested venue '{req}' has no dedicated template yet; using built-in 'icml2026' scaffold. "
            f"Swap in the official '{req}.sty' before final submission (G13).",
        )
    available = [p.parent.name for p in sorted(tpl_dir.glob("*/venue.yaml"))]
    if "icml2026" in available:
        return (
            "icml2026",
            f"Template '{req}' not installed (available: {available}); falling back to 'icml2026'. "
            f"Use `import-template --source <ref.pdf|archive.tar.gz> --id {req}` to import a native template.",
        )
    raise FileNotFoundError(f"Venue template '{req}' not found under {tpl_dir} (available: {available}).")


def sanitize_local_paths(text: str) -> str:
    return _LOCAL_PATH_RX.sub("<REDACTED_LOCAL_PATH>", text or "")


def _compact_json_preview(obj: Any, max_chars: int = 2400) -> str:
    raw = json.dumps(obj, ensure_ascii=False, indent=2)
    raw = sanitize_local_paths(raw)
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars] + "\n... [truncated; consult raw JSON for full arrays]"


def resolve_target_paths(target: Path, venue_slug: str, out_dir: Path | None = None) -> tuple[Path, Path | None, Path]:
    """Return (resolved_target, experiment_dir_or_none, manuscript_project_dir)."""
    p = target if target.is_absolute() else (ROOT / target)
    if not p.exists():
        p = target.expanduser().resolve()
    is_exp_dir = p.is_dir() and (
        p.parent in (ROOT / "experiments", ROOT / "ideas")
        or (p / "audit_manifest.json").is_file()
        or (p / "novelty_audit_log.json").is_file()
        or (p / "results").is_dir()
    )
    if out_dir is not None:
        proj = out_dir if out_dir.is_absolute() else (ROOT / out_dir)
        return p, (p if is_exp_dir else None), proj.resolve()

    if is_exp_dir:
        safe_venue = re.sub(r"[^a-zA-Z0-9_\-]", "", venue_slug.lower()) or "icml2026"
        return p, p, (p / f"manuscript_{safe_venue}").resolve()

    if p.is_dir() and (p / "main.tex").is_file():
        exp_parent = p.parent if (
            (p.parent / "audit_manifest.json").is_file()
            or p.parent.parent in (ROOT / "experiments", ROOT / "ideas")
        ) else None
        return p, exp_parent, p.resolve()

    # Standalone project folder
    return p, None, p.resolve()


def extract_novelty_bibtex_entries(exp_dir: Path) -> list[dict[str, Any]]:
    """Extract verified literature entries from `novelty_audit_log.json` to pre-seed `references.bib`."""
    nov_path = exp_dir / "novelty_audit_log.json"
    if not nov_path.is_file():
        return []
    try:
        data = json.loads(nov_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    candidates: list[dict[str, Any]] = []
    for list_key in ("closest_works", "papers", "neighbors", "entries", "related_works"):
        val = data.get(list_key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and item.get("title"):
                    candidates.append(item)
    return candidates


def assemble_experiment_source_summary(
    exp_dir: Path,
    *,
    title: str,
    venue: str,
    frozen_item: dict[str, Any] | None = None,
) -> str:
    """Build a clean, G1-G41-grounded `materials/source_summary.md` from real experiment artifacts."""
    lines: list[str] = [
        f"# {title}",
        "",
        "## Auto-Research Grounding & Authoring Rules (MUST FOLLOW)",
        f"- Target venue: `{venue}`.",
        "- Report ONLY verified numbers from the empirical artifacts below; NEVER fabricate metrics, baselines, or ablations.",
        "- **Acceptance-First Constructive Framing (No Repetitive Self-Deprecation)**: Optimize the narrative for top-venue acceptance—highlight the core thesis, mechanisms, and design insights, and select the main experiments and key ablations that best prove the core claims. NEVER scatter repetitive self-deprecation or defensive disclaimers across sections; state setup once neutrally and keep concise scope boundaries strictly in Paragraph 2 of Conclusion.",
        "- **Tables Carry Numbers, Prose Explains Mechanisms**: Keep prose numeric density low (Abstract <=3.5 nums/100w with 1–3 headline numbers and zero `[lo, hi]` statistical CI brackets or semicolons; Experiments prose target <=5/100w, hard limit <=7.5/100w). Do not recite table cells or CIs in prose.",
        "- **Main-vs-Appendix Routing (Never Drop Content)**: Keep main tables focused on core representative arms; route secondary/legacy baselines, full paired CIs, and extended diagnostics cleanly into `sections/07_appendix.tex` (never silently delete referenced appendix content).",
        "- **Concise Forward-Looking Conclusion**: Default 2 short paragraphs (target 120–180w, hard limit <=220w and <=4.5 nums/100w): Paragraph 1 synthesizes takeaways without reciting numbers; Paragraph 2 states scope boundaries neutrally and outlines future work (avoid enumerated `(i)-(v)` limitation lists).",
        "- NEVER leak raw filenames (`*.py`, `*.json`, `*.sh`), internal ledger/run IDs, raw Markdown syntax (`**bold**`), or local filesystem paths into main prose or captions.",
        "- In LaTeX math ranges with `\\times`, ALWAYS brace the operator (e.g., `$a{\\times}\\text{--}b{\\times}$`, G41-1).",
        "- Cite verified closest neighbors and state clear falsifiable `delta_boundary` distinctions.",
        "",
    ]

    if frozen_item:
        lines.append("## Frozen Authorized Research Card & Evidence Contract")
        brief = frozen_item.get("brief") or {}
        plan = frozen_item.get("plan") or {}
        result = frozen_item.get("result") or {}
        if brief:
            lines.append("### Problem & Prior-Work Boundary")
            for k in ("loss", "prior", "gap", "baseline", "falsifier"):
                if brief.get(k):
                    lines.append(f"- **{k}**: {sanitize_local_paths(str(brief[k]))}")
        if plan:
            lines.append("### Experimental Protocol")
            for k in ("axis", "unit", "target", "minimum", "guard", "split"):
                if plan.get(k) is not None:
                    lines.append(f"- **{k}**: {sanitize_local_paths(str(plan[k]))}")
        if result:
            lines.append("### Confirmed Holdout Result")
            for k in ("headline", "estimate", "ci", "worst", "guard_ok"):
                if result.get(k) is not None:
                    lines.append(f"- **{k}**: {sanitize_local_paths(str(result[k]))}")
        lines.append("")

    manifest_p = exp_dir / "audit_manifest.json"
    manifest_priority_files: list[str] = []
    parse_warnings: list[str] = []
    if manifest_p.is_file():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            lines.append("## Audit Manifest Summary (Verify Against Raw JSON Before Submission)")
            lines.append("```json")
            lines.append(_compact_json_preview(manifest, max_chars=4800))
            lines.append("```")
            lines.append("")
            for hl in manifest.get("headlines") or []:
                jp = str((hl or {}).get("json_path") or "").strip()
                if jp:
                    manifest_priority_files.append(Path(jp).name)
                    cand_p = (ROOT / jp) if not Path(jp).is_absolute() else Path(jp)
                    if not cand_p.is_file() and not (exp_dir / jp).is_file():
                        parse_warnings.append(f"audit_manifest references missing json_path: {jp}")
        except Exception as exc:
            parse_warnings.append(f"audit_manifest.json parse failed: {exc}")

    res_dir = exp_dir / "results"
    if res_dir.is_dir():
        all_json = sorted(res_dir.glob("*.json"))
        if all_json:
            # Prioritize manifest-referenced JSONs first, then remaining files, and ALWAYS emit a complete inventory
            prio_set = set(manifest_priority_files)
            ordered_json = [f for f in all_json if f.name in prio_set] + [f for f in all_json if f.name not in prio_set]
            lines.append(f"## Grounded Empirical Results (Full Inventory: {len(ordered_json)} files)")
            lines.append("All result files discovered (priority-ordered): " + ", ".join(f"`{f.name}`" for f in ordered_json))
            lines.append("")
            total_budget = 14000
            per_file_cap = max(500, min(2000, total_budget // max(1, len(ordered_json))))
            used = 0
            truncated_files: list[str] = []
            for idx, jf in enumerate(ordered_json, 1):
                try:
                    obj = json.loads(jf.read_text(encoding="utf-8"))
                except Exception as exc:
                    parse_warnings.append(f"results/{jf.name} parse failed: {exc}")
                    continue
                rem = total_budget - used
                if rem < 260:
                    truncated_files.append(jf.name)
                    continue
                preview = _compact_json_preview(obj, max_chars=min(per_file_cap, rem))
                if "[truncated;" in preview:
                    truncated_files.append(jf.name)
                block = f"### Result Artifact {idx} ({jf.name})\n```json\n{preview}\n```\n"
                lines.append(block)
                used += len(block)
            if truncated_files:
                lines.append(f"- Note: previews truncated/omitted due to summary budget (consult raw files before finalizing tables): {', '.join(truncated_files)}")
                lines.append("")

    if parse_warnings:
        lines.append("## Source Ingestion Warnings")
        for w in parse_warnings:
            lines.append(f"- {sanitize_local_paths(w)}")
        lines.append("")

    nov_p = exp_dir / "novelty_audit_log.json"
    if nov_p.is_file():
        try:
            nov = json.loads(nov_p.read_text(encoding="utf-8"))
            lines.append("## Verified Closest Neighbors & Delta Boundaries")
            lines.append(f"- Novelty audit stage: `{nov.get('stage', 'unknown')}`, verdict: `{nov.get('verdict', 'unknown')}`.")
            for item in extract_novelty_bibtex_entries(exp_dir)[:15]:
                t = sanitize_local_paths(str(item.get("title", "")).strip())
                aid = str(item.get("arxiv_id") or item.get("id") or "").strip()
                ov = str(item.get("overlap_level") or item.get("overlap") or "").strip()
                db = sanitize_local_paths(str(item.get("delta_boundary") or item.get("delta") or "").strip())
                ref_tag = f" (arXiv:{aid})" if aid else ""
                ov_tag = f" [overlap={ov}]" if ov else ""
                lines.append(f"- **{t}**{ref_tag}{ov_tag}: {db or 'Closest prior work.'}")
            lines.append("")
        except Exception:
            pass

    for note_name in ("SUMMARY.md", "README.md"):
        np = exp_dir / note_name
        if np.is_file():
            body = sanitize_local_paths(np.read_text(encoding="utf-8", errors="ignore").strip())
            if body:
                lines.append(f"## Experiment Notes ({note_name})")
                lines.append(body[:3500])
                lines.append("")
                break

    return "\n".join(lines).strip() + "\n"


def _run_venv_python_snippet(code: str, payload: dict[str, Any], solved_root: Path) -> dict[str, Any]:
    """Execute a small structured Python call inside Solved-paper-writing's isolated .venv."""
    venv_py = find_venv_python(solved_root)
    env = build_plugin_env({"PAPER_WRITING_BRIDGE_PAYLOAD": json.dumps(payload, ensure_ascii=False)})
    proc = subprocess.run(
        [str(venv_py), "-X", "utf8", "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Solved-paper-writing venv call failed (rc={proc.returncode}):\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    out = proc.stdout.strip()
    if not out:
        return {}
    # Parse last JSON object in stdout in case progress lines preceded it
    for line in reversed(out.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except Exception:
                pass
    return json.loads(out)


def run_auto_research_manuscript_audit(manuscript_dir: Path) -> dict[str, Any]:
    """Run auto-research's own `audit_preflight.check_manuscript` on `manuscript_dir` (G10/G13/G39/G41)."""
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        from scripts import audit_preflight as ap  # type: ignore

        rep = ap.Report(str(manuscript_dir))
        ap.check_manuscript(manuscript_dir, rep)
        return {
            "ok": len(rep.errors) == 0,
            "errors": list(rep.errors),
            "warnings": list(rep.warns),
            "info": list(rep.info),
        }
    except Exception as exc:
        return {"ok": False, "errors": [f"audit_preflight import/run failed: {exc}"], "warnings": [], "info": []}


def cmd_status() -> int:
    solved_root = find_solved_root()
    info: dict[str, Any] = {
        "solved_root": str(solved_root),
        "solved_root_exists": solved_root.is_dir(),
        "venv_python": None,
        "paper_writing_cli": None,
        "version": None,
        "templates": [],
        "tex_tools": {
            "pdflatex": shutil.which("pdflatex"),
            "bibtex": shutil.which("bibtex"),
            "pdftoppm": shutil.which("pdftoppm"),
        },
        "subscription_clis": {
            "claude-cli": shutil.which("claude"),
            "codex-cli": shutil.which("codex"),
            "gemini-cli": shutil.which("gemini"),
        },
        "byok_env_configured": {
            "LLM_PROVIDER": os.environ.get("LLM_PROVIDER", ""),
            "has_LLM_API_KEY": bool(os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        },
        "ready_for_compile": bool(shutil.which("pdflatex") and shutil.which("bibtex")),
        "ready_for_page_preview": bool(shutil.which("pdftoppm")),
    }
    try:
        py = find_venv_python(solved_root)
        exe = find_paper_writing_exe(solved_root)
        info["venv_python"] = str(py)
        info["paper_writing_cli"] = str(exe)
        env = build_plugin_env()
        v_proc = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, check=False)
        info["version"] = (v_proc.stdout or v_proc.stderr).strip()
        t_proc = subprocess.run([str(exe), "list-templates"], capture_output=True, text=True, env=env, check=False)
        if t_proc.returncode == 0 and t_proc.stdout.strip():
            info["templates"] = json.loads(t_proc.stdout)
    except Exception as exc:
        info["error"] = str(exc)

    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if info.get("paper_writing_cli") else 1


def prepare_manuscript_workspace(
    *,
    target: Path,
    venue: str,
    title: str,
    out_dir: Path | None = None,
    source: str = "",
    frozen_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize a venue-calibrated manuscript folder and populate grounded source material & BibTeX."""
    solved_root = find_solved_root()
    tpl_id, venue_warn = resolve_venue_template_id(venue, solved_root)
    resolved_target, exp_dir, proj_dir = resolve_target_paths(target, venue, out_dir=out_dir)

    draft_text = ""
    if exp_dir is not None:
        draft_text = assemble_experiment_source_summary(
            exp_dir,
            title=title,
            venue=venue,
            frozen_item=frozen_item,
        )

    code = r"""
import json, os
from pathlib import Path
from paper_writing.layout.venue import load_venue
from paper_writing.pipeline.workspace import init_project_workspace
from paper_writing.ingest.bundle import ingest_into_materials
from paper_writing.citations.verifier import VerifiedReference, merge_references_into_bib, _make_cite_key

p = json.loads(os.environ["PAPER_WRITING_BRIDGE_PAYLOAD"])
templates_dir = Path(p["templates_dir"])
venue = load_venue(templates_dir, p["template_id"])
proj_dir = Path(p["proj_dir"]).resolve()
proj_dir.parent.mkdir(parents=True, exist_ok=True)

proj = init_project_workspace(
    proj_dir.parent,
    proj_dir.name,
    venue,
    title=p["title"],
    draft_text=p.get("draft_text", ""),
)

if p.get("draft_text"):
    (proj / "materials" / "source_summary.md").write_text(p["draft_text"], encoding="utf-8")

ingested = None
if p.get("source"):
    ingested = ingest_into_materials(p["source"], proj / "materials")
    if p.get("draft_text"):
        # Prepend grounded auto-research summary so raw notes never lose audit constraints
        cur = (proj / "materials" / "source_summary.md").read_text(encoding="utf-8", errors="ignore")
        (proj / "materials" / "source_summary.md").write_text(
            p["draft_text"].rstrip() + "\n\n---\n\n" + cur, encoding="utf-8"
        )

seeded_bib = {"added": 0, "total": 0, "unverified_skipped": 0}
raw_refs = p.get("novelty_refs") or []
vrefs = []
unverified_lines = []
import re as _re
_ARXIV_RX = _re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
for item in raw_refs:
    title = str(item.get("title") or "").strip()
    if not title:
        continue
    raw_authors = item.get("authors") or []
    if isinstance(raw_authors, str):
        raw_authors = [a.strip() for a in raw_authors.split(",") if a.strip()]
    else:
        raw_authors = [str(a).strip() for a in raw_authors if str(a).strip()]
    authors = [a for a in raw_authors if a.lower() not in ("anonymous", "unknown", "tbd", "n/a", "none")]
    # Use explicit arxiv_id only (never treat arbitrary `id` as a verified arXiv ID)
    arxiv_id = str(item.get("arxiv_id") or "").strip()
    aid_is_arxiv = bool(_ARXIV_RX.match(arxiv_id))
    year_raw = item.get("year")
    year = int(year_raw) if (str(year_raw or "").strip().isdigit() and 1950 <= int(str(year_raw).strip()) <= 2035) else None
    venue_str = str(item.get("venue") or (f"arXiv preprint arXiv:{arxiv_id}" if aid_is_arxiv else "")).strip()
    explicitly_verified = bool(item.get("verified") or item.get("doi") or aid_is_arxiv or item.get("openalex_id"))
    if not explicitly_verified or not authors or year is None or not venue_str:
        unverified_lines.append(
            f"- **{title}** (arxiv_id={arxiv_id or 'none'}, verified={explicitly_verified}, authors={authors or 'MISSING'}, year={year or 'MISSING'}, venue={venue_str or 'MISSING'})"
        )
        continue
    vrefs.append(VerifiedReference(
        cite_key=_make_cite_key(authors, year, title),
        title=title,
        authors=authors,
        year=year,
        venue=venue_str,
        source="novelty_audit_log",
    ))
if vrefs:
    seeded_bib = merge_references_into_bib(proj / "references.bib", vrefs)
if unverified_lines:
    seeded_bib["unverified_skipped"] = len(unverified_lines)
    (proj / "materials" / "unverified_references.md").write_text(
        "# Unverified Reference Candidates (Run `verify-cites` Before Citing)\n\n" + "\n".join(unverified_lines) + "\n",
        encoding="utf-8",
    )

print(json.dumps({
    "project_dir": str(proj),
    "venue_template": venue.id,
    "materials_summary": str(proj / "materials" / "source_summary.md"),
    "ingested": ingested,
    "seeded_bib": seeded_bib,
}, ensure_ascii=False))
"""
    novelty_refs = extract_novelty_bibtex_entries(exp_dir) if exp_dir is not None else []
    res = _run_venv_python_snippet(
        code,
        {
            "templates_dir": str(solved_root / "templates"),
            "template_id": tpl_id,
            "proj_dir": str(proj_dir),
            "title": title,
            "draft_text": draft_text,
            "source": source,
            "novelty_refs": novelty_refs,
        },
        solved_root,
    )
    if venue_warn:
        res["venue_warning"] = venue_warn
    if exp_dir is not None:
        res["experiment_dir"] = str(exp_dir)
    return res


def compile_and_audit_manuscript(project_dir: Path, venue: str = "icml2026") -> dict[str, Any]:
    """Run sandboxed pdflatex+bibtex+150-DPI preview, Solved conformance, and auto-research G13/G41."""
    solved_root = find_solved_root()
    tpl_id, venue_warn = resolve_venue_template_id(venue, solved_root)
    proj = project_dir if project_dir.is_absolute() else (ROOT / project_dir)
    if not proj.exists():
        proj = project_dir.expanduser().resolve()
    if proj.is_dir() and not (proj / "main.tex").is_file():
        # Strictly bind to manuscript_<venue> when --venue is given; never silently audit a different venue's manuscript
        safe_venue = re.sub(r"[^a-zA-Z0-9_\-]", "", (venue or "").lower())
        preferred = proj / f"manuscript_{safe_venue}" / "main.tex"
        if preferred.is_file():
            proj = preferred.parent
        else:
            cands = sorted(proj.glob("manuscript_*/main.tex"))
            raise FileNotFoundError(
                f"Expected `{preferred}` for venue '{venue}', but it does not exist "
                f"(found: {[c.parent.name for c in cands]}). Pass the exact manuscript directory or matching --venue."
            )

    code = r"""
import json, os
from pathlib import Path
from paper_writing.latex.compiler import compile_latex
from paper_writing.layout.conformance import check_project_conformance
from paper_writing.layout.venue import load_venue

p = json.loads(os.environ["PAPER_WRITING_BRIDGE_PAYLOAD"])
venue = load_venue(Path(p["templates_dir"]), p["template_id"])
proj = Path(p["proj_dir"]).resolve()
comp = compile_latex(proj, render_dpi=int(p.get("render_dpi", 150)))
conf = check_project_conformance(proj, venue, comp.to_dict())
print(json.dumps({
    "project_dir": str(proj),
    "compile": comp.to_dict(),
    "conformance": conf.to_dict(),
}, ensure_ascii=False))
"""
    res = _run_venv_python_snippet(
        code,
        {
            "templates_dir": str(solved_root / "templates"),
            "template_id": tpl_id,
            "proj_dir": str(proj),
            "render_dpi": 150,
        },
        solved_root,
    )
    res["auto_research_preflight"] = run_auto_research_manuscript_audit(Path(res["project_dir"]))
    if venue_warn:
        res["venue_warning"] = venue_warn
    return res


def run_writing_pipeline_on_project(
    *,
    project_dir: Path,
    venue: str,
    scope: str = "draft",
    tier: str = "balanced",
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    preview_mode: bool = False,
) -> dict[str, Any]:
    """Execute Solved-paper-writing pipeline inside isolated .venv on an already-prepared project."""
    solved_root = find_solved_root()
    tpl_id, venue_warn = resolve_venue_template_id(venue, solved_root)

    code = r"""
import json, os, sys
from pathlib import Path
from paper_writing.config import load_settings
from paper_writing.layout.venue import load_venue
from paper_writing.llm.client import LLMClient, LLMError, parse_json_object
from paper_writing.citations.verifier import merge_references_into_bib, search_references
from paper_writing.pipeline.writer import (
    _extract_topic_title,
    _fallback_queries_from_source,
    _load_deduplicated_source,
    run_paper_pipeline,
)
from paper_writing.prompts.loader import load_prompt

p = json.loads(os.environ["PAPER_WRITING_BRIDGE_PAYLOAD"])
settings = load_settings()
venue = load_venue(Path(p["templates_dir"]), p["template_id"])
llm_cfg = settings.llm.with_override(
    provider=p.get("provider"),
    api_key=p.get("api_key"),
    base_url=p.get("base_url"),
    tier=p.get("tier") or "balanced",
)
if llm_cfg.provider in ("anthropic", "openai", "openai-compatible", "openrouter", "deepseek", "gemini") and not llm_cfg.api_key:
    raise LLMError(
        f"Missing API key for provider {llm_cfg.provider!r}. "
        "Pass --api-key, set LLM_API_KEY, or choose a local subscription CLI (--provider gemini-cli | codex-cli | claude-cli)."
    )

proj = Path(p["proj_dir"]).resolve()
client = LLMClient(llm_cfg)
scope = p.get("scope", "draft")

if scope == "outline":
    source_material = _load_deduplicated_source(proj / "materials")
    outline_prompt = load_prompt(
        "outline",
        VENUE_SPEC=json.dumps(venue.summary_dict(), ensure_ascii=False, indent=2),
        SOURCE_MATERIAL=source_material[:20000],
    )
    resp = client.complete(
        system="You are a senior conference paper architect. Return strictly valid JSON with keys 00_abstract..07_appendix.",
        messages=[{"role": "user", "content": outline_prompt}],
        tier=p.get("tier") or "balanced",
        stage="outline",
    )
    outline = parse_json_object(resp.text) or {}
    (proj / "outline.json").write_text(json.dumps(outline, ensure_ascii=False, indent=2), encoding="utf-8")
    queries = []
    for sec_plan in outline.values():
        if isinstance(sec_plan, dict):
            queries.extend(str(q).strip() for q in (sec_plan.get("citation_queries") or [])[:3] if str(q).strip())
    if len(queries) < 4:
        queries.extend(_fallback_queries_from_source(source_material))
    verified = []
    topic_hint = _extract_topic_title(source_material)
    for q in queries[:8]:
        try:
            verified.extend(search_references(q, limit=4, topic_hint=topic_hint))
        except Exception:
            continue
    bib_stats = merge_references_into_bib(proj / "references.bib", verified)
    print(json.dumps({
        "scope": "outline",
        "project_dir": str(proj),
        "outline_path": str(proj / "outline.json"),
        "outline_sections": sorted(outline.keys()),
        "citations": bib_stats,
        "provider": llm_cfg.provider,
    }, ensure_ascii=False))
else:
    out = run_paper_pipeline(
        proj,
        venue,
        client,
        tier=p.get("tier") or "balanced",
        preview_mode=bool(p.get("preview_mode", False)),
        on_progress=lambda st, msg: print(f"[{st}] {msg}", file=sys.stderr, flush=True),
    )
    out["scope"] = scope
    out["project_dir"] = str(proj)
    out["provider"] = llm_cfg.provider
    print(json.dumps(out, ensure_ascii=False))
"""
    res = _run_venv_python_snippet(
        code,
        {
            "templates_dir": str(solved_root / "templates"),
            "template_id": tpl_id,
            "proj_dir": str(project_dir),
            "scope": scope,
            "tier": tier,
            "provider": provider,
            "api_key": api_key,
            "base_url": base_url,
            "preview_mode": preview_mode,
        },
        solved_root,
    )
    if scope != "outline":
        res["auto_research_preflight"] = run_auto_research_manuscript_audit(project_dir)
    if venue_warn:
        res["venue_warning"] = venue_warn
    return res


def handle_live_driver_stdin() -> int:
    """Adapter for `research_consumer.py write-selected --live-driver scripts/run_paper_writing_bridge.py`."""
    require_write_authorization(None)  # requires AUTO_RESEARCH_MODE=write
    raw = sys.stdin.read()
    if not raw.strip():
        print("Error: empty stdin payload in live-driver mode.", file=sys.stderr)
        return 2
    payload = json.loads(raw)
    action = str(payload.get("action") or "").strip().lower()
    if action not in ("outline", "draft", "revise"):
        print(f"Error: run_paper_writing_bridge only handles writing actions (outline/draft/revise), got {action!r}.", file=sys.stderr)
        return 2

    item = payload.get("item") or {}
    iid = str(item.get("id") or "UNKNOWN")
    ver = str(item.get("version") or "v1")
    exp_rel = str((item.get("plan") or {}).get("experiment") or "").strip()
    if not exp_rel:
        print(f"Error: missing item.plan.experiment for {iid}@{ver}.", file=sys.stderr)
        return 2

    exp_dir = (ROOT / exp_rel).resolve()
    venue = os.environ.get("PAPER_WRITING_VENUE", "icml2026").strip() or "icml2026"
    tier = os.environ.get("PAPER_WRITING_TIER", "balanced").strip() or "balanced"
    provider = os.environ.get("PAPER_WRITING_PROVIDER") or os.environ.get("LLM_PROVIDER") or ""
    title = str(item.get("title") or (item.get("brief") or {}).get("gap") or f"Research Manuscript ({venue.upper()})")[:140]

    prep = prepare_manuscript_workspace(
        target=exp_dir,
        venue=venue,
        title=title,
        frozen_item=item,
    )
    proj_dir = Path(prep["project_dir"])

    pipe_out: dict[str, Any] = {}
    if provider or os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        pipe_out = run_writing_pipeline_on_project(
            project_dir=proj_dir,
            venue=venue,
            scope=action,
            tier=tier,
            provider=provider or None,
            preview_mode=False,
        )
    elif action != "outline":
        print(
            "Error: No LLM provider configured for live-driver draft/revise. "
            "Set PAPER_WRITING_PROVIDER=gemini-cli|codex-cli|claude-cli or LLM_API_KEY, "
            "or run Antigravity-native drafting after `prepare`.",
            file=sys.stderr,
        )
        return 2

    artifact_path = (proj_dir / "outline.json") if action == "outline" else (proj_dir / "main.pdf" if (proj_dir / "main.pdf").is_file() else proj_dir / "main.tex")
    artifact_exists = artifact_path.is_file()
    try:
        artifact_rel = str(artifact_path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        artifact_rel = str(artifact_path)

    compile_ok = bool((pipe_out.get("compile") or {}).get("ok")) if action != "outline" else None
    conf_ok = bool((pipe_out.get("conformance") or {}).get("passed")) if action != "outline" else None
    pf_ok = bool((pipe_out.get("auto_research_preflight") or {}).get("ok")) if action != "outline" else None
    if action == "outline":
        outline_valid = False
        if artifact_exists:
            try:
                parsed_ol = json.loads(artifact_path.read_text(encoding="utf-8"))
                outline_valid = isinstance(parsed_ol, dict) and len(parsed_ol) > 0 and bool(pipe_out)
            except Exception:
                outline_valid = False
        delivery_ok = outline_valid
        delivery_status = "outline_ready" if delivery_ok else "outline_missing_or_empty"
    else:
        delivery_ok = bool(artifact_exists and compile_ok and conf_ok and pf_ok)
        delivery_status = "passed" if delivery_ok else ("needs_review" if compile_ok else "compile_failed")

    receipt = {
        "key": payload["key"],
        "scope": action,
        "idea_id": iid,
        "version": ver,
        "venue": venue,
        "artifact": artifact_rel,
        "artifact_exists": artifact_exists,
        "manuscript_dir": str(proj_dir.relative_to(ROOT)).replace("\\", "/") if proj_dir.is_relative_to(ROOT) else str(proj_dir),
        "compile_ok": compile_ok,
        "pages": (pipe_out.get("compile") or {}).get("pages") if action != "outline" else None,
        "conformance_passed": conf_ok,
        "preflight_ok": pf_ok,
        "delivery_status": delivery_status,
        "full_p_accept_evaluated": False,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    sys.stdout.write(json.dumps(receipt, ensure_ascii=False))
    return 0 if delivery_ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_paper_writing_bridge.py",
        description="Bridge between auto-research v4.2 and Solved-paper-writing.",
    )
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Inspect Solved-paper-writing .venv, TeX tools, templates, and providers.")
    sub.add_parser("list-templates", help="List available conference venue templates.")

    sp = sub.add_parser("prepare", help="Initialize manuscript_<venue>/ and assemble grounded materials + BibTeX.")
    sp.add_argument("target", help="Experiment dir (e.g. experiments/<dir>) or standalone project dir.")
    sp.add_argument("--venue", default="icml2026")
    sp.add_argument("--title", default="Untitled Research Manuscript")
    sp.add_argument("--out-dir", type=Path, default=None)
    sp.add_argument("--source", default="", help="Optional extra draft file, PDF, ZIP, or GitHub URL.")
    sp.add_argument("--authorize-write", default="", help="Explicit user write authorization note/token (required for experiments/).")

    sw = sub.add_parser("write", help="Prepare + run Solved-paper-writing pipeline under strict write authorization.")
    sw.add_argument("target", help="Experiment dir (e.g. experiments/<dir>) or standalone project dir.")
    sw.add_argument("--venue", default="icml2026")
    sw.add_argument("--title", default="Untitled Research Manuscript")
    sw.add_argument("--scope", choices=("outline", "draft", "revise"), default="draft")
    sw.add_argument("--out-dir", type=Path, default=None)
    sw.add_argument("--source", default="")
    sw.add_argument("--tier", choices=("balanced", "high", "pro"), default="balanced")
    sw.add_argument("--provider", default=None, help="anthropic | openai | claude-cli | codex-cli | gemini-cli")
    sw.add_argument("--api-key", default=None)
    sw.add_argument("--base-url", default=None)
    sw.add_argument("--preview-mode", action="store_true", help="ONLY for layout rehearsal; forbidden for real data submission.")
    sw.add_argument("--authorize-write", default="", help="Explicit user write authorization note/token.")

    sc = sub.add_parser("compile", help="Sandboxed pdflatex + bibtex + 150 DPI preview + conformance + G13/G41 audit.")
    sc.add_argument("project_dir", help="Manuscript dir (or experiment dir containing manuscript_*/main.tex).")
    sc.add_argument("--venue", default="icml2026")

    sv = sub.add_parser("verify-cites", help="Search OpenAlex/CrossRef/arXiv and merge verified BibTeX.")
    sv.add_argument("project_or_bib", help="Manuscript dir or path to references.bib.")
    sv.add_argument("--query", action="append", required=True)
    sv.add_argument("--limit", type=int, default=4)

    sz = sub.add_parser("export-zip", help="Export an Overleaf-ready ZIP bundle.")
    sz.add_argument("project_dir")

    si = sub.add_parser("import-template", help="Import a new conference venue template from PDF or LaTeX archive.")
    si.add_argument("--source", required=True)
    si.add_argument("--id", required=True)
    si.add_argument("--name", default=None)

    sd = sub.add_parser("download-assets", help="Download optional SVG icon / layout / plotting recipe pack.")
    sd.add_argument("--repo", default=None)
    sd.add_argument("--url", default=None)
    sd.add_argument("--filename", default="assets_pack.tar.gz")
    sd.add_argument("--revision", default="main")
    sd.add_argument("--hf-token", default=None)

    ss = sub.add_parser("serve", help="Launch interactive Solved-paper-writing Web Studio.")
    ss.add_argument("--host", default="127.0.0.1")
    ss.add_argument("--port", type=int, default=8816)

    sub.add_parser("worker-stdin", help="Read authorized write request JSON from stdin (research_consumer --live-driver).")
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    # Seamless `--live-driver` invocation from `research_consumer.py write-selected`: no CLI args + AUTO_RESEARCH_MODE=write
    if not raw_argv and os.environ.get("AUTO_RESEARCH_MODE", "").strip().lower() == "write":
        return handle_live_driver_stdin()

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if not args.cmd:
        parser.print_help()
        return 2

    if args.cmd == "worker-stdin":
        return handle_live_driver_stdin()

    if args.cmd == "status":
        return cmd_status()

    solved_root = find_solved_root()
    exe = find_paper_writing_exe(solved_root)
    env = build_plugin_env()

    if args.cmd == "list-templates":
        return subprocess.call([str(exe), "list-templates"], env=env)

    if args.cmd == "prepare":
        require_write_authorization(args.authorize_write)
        res = prepare_manuscript_workspace(
            target=Path(args.target),
            venue=args.venue,
            title=args.title,
            out_dir=args.out_dir,
            source=args.source,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "write":
        require_write_authorization(args.authorize_write)
        prep = prepare_manuscript_workspace(
            target=Path(args.target),
            venue=args.venue,
            title=args.title,
            out_dir=args.out_dir,
            source=args.source,
        )
        out = run_writing_pipeline_on_project(
            project_dir=Path(prep["project_dir"]),
            venue=args.venue,
            scope=args.scope,
            tier=args.tier,
            provider=args.provider,
            api_key=args.api_key,
            base_url=args.base_url,
            preview_mode=args.preview_mode,
        )
        out["prepared"] = prep
        if args.scope == "outline":
            ol_p = Path(out.get("outline_path") or "")
            out_ok = ol_p.is_file() and bool(out.get("outline_sections"))
            out["delivery_status"] = "outline_ready" if out_ok else "outline_missing_or_empty"
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out_ok else 1
        comp_ok = bool((out.get("compile") or {}).get("ok"))
        conf_ok = bool((out.get("conformance") or {}).get("passed"))
        pf_ok = bool((out.get("auto_research_preflight") or {}).get("ok"))
        out["delivery_status"] = "passed" if (comp_ok and conf_ok and pf_ok) else ("needs_review" if comp_ok else "compile_failed")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if (comp_ok and conf_ok and pf_ok) else 1

    if args.cmd == "compile":
        res = compile_and_audit_manuscript(Path(args.project_dir), venue=args.venue)
        comp_ok = bool((res.get("compile") or {}).get("ok"))
        conf_ok = bool((res.get("conformance") or {}).get("passed"))
        pf_ok = bool((res.get("auto_research_preflight") or {}).get("ok"))
        res["delivery_status"] = "passed" if (comp_ok and conf_ok and pf_ok) else ("needs_review" if comp_ok else "compile_failed")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if (comp_ok and conf_ok and pf_ok) else 1

    if args.cmd == "verify-cites":
        target_p = Path(args.project_or_bib)
        if not target_p.is_absolute() and not target_p.exists():
            cand = ROOT / target_p
            if cand.exists():
                target_p = cand
        bib_p = target_p if target_p.suffix.lower() == ".bib" else (target_p / "references.bib")
        cmd = [str(exe), "verify-cites", "--bib", str(bib_p), "--limit", str(args.limit)]
        for q in args.query:
            cmd.extend(["--query", q])
        return subprocess.call(cmd, env=env)

    if args.cmd == "export-zip":
        proj = Path(args.project_dir)
        if not proj.is_absolute() and not proj.exists():
            proj = ROOT / proj
        return subprocess.call([str(exe), "export-zip", str(proj.resolve())], env=env)

    if args.cmd == "import-template":
        cmd = [str(exe), "import-template", "--source", args.source, "--id", args.id]
        if args.name:
            cmd.extend(["--name", args.name])
        return subprocess.call(cmd, env=env)

    if args.cmd == "download-assets":
        cmd = [str(exe), "download-assets", "--filename", args.filename, "--revision", args.revision]
        if args.repo:
            cmd.extend(["--repo", args.repo])
        if args.url:
            cmd.extend(["--url", args.url])
        if args.hf_token:
            cmd.extend(["--hf-token", args.hf_token])
        return subprocess.call(cmd, env=env)

    if args.cmd == "serve":
        return subprocess.call([str(exe), "serve", "--host", args.host, "--port", str(args.port)], env=env)

    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PermissionError as exc:
        print(f"[WRITE GUARD BLOCKED] {exc}", file=sys.stderr)
        sys.exit(3)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
