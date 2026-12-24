#!/usr/bin/env python3
"""
audit_preflight.py — paper-level forensic preflight (PLAYBOOK §14 v4.0, RED_TEAM_AUDIT_GATES.md).

Born from the 2026-12-13 dual red-team audit, where 5/5 "sealed" ICML drafts were broken by issues that a
script can flag in seconds: paper constants != run config, outcome-sorted task selection, re-used initial
states, `.mean()` log-prob reduction, false boolean checks hidden in result JSON, placeholders / internal
code names in the PDF, missing Impact Statement, uncited high-overlap prior work, and unexplained
"12% -> 92%"-style gains or saturated-benchmark claims.

It is a *triage* tool: ERROR = must fix before Gate-A / freeze; WARN = a human/agent must look and write the
answer into the experiment log. Passing it does NOT replace the independent red-team audit (G17).

Usage:
  python scripts/audit_preflight.py experiments/w207_rl_anatomy            # one idea dir
  python scripts/audit_preflight.py --active                              # all active ideas in the ledger
  python scripts/audit_preflight.py <dir> --json report.json              # machine-readable report
Exit code 1 if any ERROR.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ROOT = _DEFAULT_ROOT if (_DEFAULT_ROOT / "experiments").is_dir() else (_DEFAULT_ROOT / "auto-research")
LEDGER = ROOT / "docs" / "ideas" / "master_idea_ledger.json"
ACTIVE_STATUSES = {
    "ACTIVE", "IN_PROGRESS", "L3_REWORK", "SALVAGE_TO_ROBOTICS",
    "RED_TEAM_REWORK_MAIN", "RED_TEAM_MERGE_POSITION", "L1_STAGED",
    "L2_PILOT_PASS", "L4_REDTEAM_HOLD", "L5_SEALED",
    "PILOT_PASS_ACTIVE", "STAGED_OFFLINE_PREP", "CODING_TIER1_AUDIT_PENDING",
}
INACTIVE_STATUSES = {"FROZEN_RESERVE", "FALSIFIED_STOPPED", "RED_TEAM_KILLED", "MERGED_INTO_BENCH04"}

# thresholds — keep in sync with docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md §2–§4
EXPLOSIVE_DELTA_PP = 20.0
EXPLOSIVE_RATIO = 2.0
WEAK_BASELINE_PP = 20.0
SATURATED_PP = 85.0
NOVELTY_MAX_AGE_DAYS = 14
NOVELTY_MIN_SEARCHERS = 2
NOVELTY_MIN_QUERIES = 10
UNIT_BOUNDS = {"pct": (0, 100), "fraction": (0, 1), "pp": (-100, 100),
               "count": (0, math.inf), "correlation": (-1, 1), "scalar": (-math.inf, math.inf)}

PDF_FORBIDDEN = [
    (r"\bPending\b", "placeholder 'Pending'"),
    (r"auto-populated|upon completion of the ongoing|\bTODO\b|\bFIXME\b|\?\?", "unfinished-text placeholder"),
    (r"\b[\w\-]+\.py\b", "script filename printed in PDF"),
    (r"verified_\w+\.json", "internal verification file printed in PDF"),
    (r"\b(?:tab|fig|app|sec|eq):[A-Za-z_ ]{3,}", "raw LaTeX label printed in PDF"),
    (r"\bGate[ \-]?[AB]\b|\bgateB\b|\bP\d{2,3}[a-z]?\b(?=[\s,.;)])", "internal pipeline/job code name"),
    (r"C:\\\\Users|/home/\w+/|/root/", "local filesystem path"),
    (r"\b(?:VLA|BENCH|CA|W2|REF|WILD)-\d{2}\b|idea\d{2}_", "internal idea ID"),
]
SELECTION_KEY_RX = re.compile(r"sorted\([^)]*key\s*=\s*lambda[^\n]*(flip|success|sr|gain|delta|tau|score|err|fail)", re.I)
INIT_REUSE_RX = re.compile(r"inits?\s*\[\s*\w+\s*%\s*len\(|init_states?\s*\[\s*\w+\s*%")
LOGPROB_MEAN_RX = re.compile(r"(log_?prob|lp_full|logp)[^\n]*\.mean\(\s*dim\s*=\s*\(?\s*[12]", re.I)
WIN_PATH_RX = re.compile(r"[A-Z]:\\\\Users\\\\|r\"[A-Z]:\\\\")
AXIS_LOCK_RX = re.compile(r"actions?\s*\[[^\]]*,\s*\d+\s*\]\s*=\s*0(?:\.0)?\b|\bhard_lock\b|\bz_lock\b", re.I)
SH_PREC_FORBID_RX = re.compile(r"--(?:bf16|fp16)\b|--amp\s+(?:bf16|fp16)\b|allow_tf32\s*=\s*True", re.I)
SH_ARG_NUM_RX = re.compile(r"--(max_steps|num_iters|train_steps|total_steps|n_eval|episodes)\s+(\d+)")
PY_ARGDEF_RX = re.compile(
    r"add_argument\(\s*['\"]--(max_steps|num_iters|train_steps|total_steps|n_eval|episodes)['\"][^\n)]*default\s*=\s*(\d+)"
)
LORA_RX = re.compile(r"lora_alpha\s*[:=]\s*(?:float\s*=\s*)?([\d.]+)")
RANK_RX = re.compile(r"(?:mlp_rank|attn_rank|rank)\s*=\s*(\d+)")
CHERRY_CLAIM_RX = re.compile(r"non[- ]?cherry[- ]?pick|pre[- ]?registered|without cherry[- ]?picking", re.I)
THEOREM_CLAIM_RX = re.compile(r"\b(?:we )?prove (two|three|four|five|six) (?:theorems|propositions)", re.I)
NUMWORD = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
BOOL_FLAG_RX = re.compile(r"(match|passed|_ok$|exact|verified|consistent|identical)", re.I)
STEPCAP_TEX_RX = re.compile(r"(?:max[_\\ ]*steps|step caps?|horizon|\$?T\s*=\s*)\D{0,40}?(\d{2,4})", re.I)
TIMES_DASH_RX = re.compile(r"(?<!\{)\\times(?!\})\s*(?:\\text\{--\}|--)")
DOUBLE_COUNT_CLAIM_RX = re.compile(r"\bnot\s+double[- ]count(?:ing|ed)?\b", re.I)


class Report:
    def __init__(self, target: str):
        self.target = target
        self.errors: list[str] = []
        self.warns: list[str] = []
        self.info: list[str] = []

    def e(self, gate: str, msg: str):
        self.errors.append(f"[{gate}] {msg}")

    def w(self, gate: str, msg: str):
        self.warns.append(f"[{gate}] {msg}")

    def i(self, msg: str):
        self.info.append(msg)


def rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def sh(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        return res.stdout or ""
    except Exception:
        return ""


def pdf_text(pdf: Path) -> tuple[str, int, list[str], list[str], str]:
    """Return (info, n_pages, layout_pages, reading_order_pages, backend).

    Prefers PyMuPDF (consistent block reading order across Windows/Linux/macOS); falls back to poppler `pdftotext`.
    Never fails silently: backend == "" means no extractor was available and PDF checks must be reported as skipped,
    not as missing headings. 2026-12-14 BENCH-04 audit: the same PDF gave 0 ERROR on Linux and a false G13
    'no Impact Statement' ERROR on Windows, both when `pdftotext` was absent and when Git-for-Windows `pdftotext`
    glued the left-column line in front of the right-column heading.
    """
    try:
        import pymupdf  # type: ignore
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError:
            pymupdf = None
    if pymupdf is not None:
        try:
            doc = pymupdf.open(str(pdf))
            layout = [pg.get_text("text", sort=True) for pg in doc]
            raw = [pg.get_text("text") for pg in doc]
            meta = doc.metadata or {}
            info = " ".join(str(v) for v in meta.values() if v)
            return info, doc.page_count, layout, raw, "pymupdf"
        except Exception:
            pass
    if shutil.which("pdftotext"):
        info = sh(["pdfinfo", str(pdf)]) if shutil.which("pdfinfo") else ""
        layout = sh(["pdftotext", "-layout", str(pdf), "-"]).split("\f")
        raw = sh(["pdftotext", str(pdf), "-"]).split("\f")
        m = re.search(r"Pages:\s+(\d+)", info)
        n = int(m.group(1)) if m else max(0, len([x for x in raw if x.strip()]))
        return info, n, layout, raw, "pdftotext"
    return "", 0, [], [], ""


def dotget(obj, path: str):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


# ---------------------------------------------------------------- manuscript (G13, G10, G5-claim)
def check_manuscript(mdir: Path, r: Report):
    tex = mdir / "main.tex"
    pdf = mdir / "main.pdf"
    venue_kind = "icml"
    if any(k in mdir.name.lower() for k in ("iros", "icra")):
        venue_kind = "ieee_robotics"
    elif any(k in mdir.name.lower() for k in ("rss", "corl")):
        venue_kind = "rss_corl"
    if tex.exists():
        t = tex.read_text(encoding="utf-8", errors="replace")
        if venue_kind == "icml":
            if re.search(r"\\documentclass[^%\n]*\{(ieeeconf|IEEEtran)\}", t):
                venue_kind = "ieee_robotics" if "iros" in t.lower() or "icra" in t.lower() or "ieeeconf" in t else "rss_corl"
            elif re.search(r"\\usepackage[^%\n]*\{corl|\brss\b", mdir.name.lower()):
                venue_kind = "rss_corl"
        m = THEOREM_CLAIM_RX.search(t)
        if m:
            claimed = NUMWORD[m.group(1).lower()]
            actual = len(re.findall(r"\\begin\{(theorem|proposition)\}", t))
            if actual != claimed:
                r.e("G10", f"{rel(tex)} claims to prove {claimed} theorems/propositions but defines {actual}")
        if CHERRY_CLAIM_RX.search(t):
            r.w("G5", f"{rel(tex)} claims 'pre-registered / non-cherry-picked' selection — the selection code must not sort by outcomes (see code scan)")
        if venue_kind == "icml":
            if "Impact Statement" not in t and "impact statement" not in t.lower():
                r.e("G13", f"{rel(tex)} has no Impact Statement section (mandatory at ICML)")
            if re.search(r"\\usepackage(\[[^\]]*\])?\{icml20(2[0-6])\}", t):
                r.w("G13", f"{rel(tex)} still uses an old ICML style file (replace with the target-year sty before submission)")
        for lab in re.findall(r"\\texttt\{(tab|fig|app)[:_][^}]*\}", t):
            r.e("G13", f"{rel(tex)} prints a raw label inside \\texttt{{}} ({lab}:...)")
        td_hits = TIMES_DASH_RX.findall(t)
        if td_hits:
            r.w("G41", f"{rel(tex)} has {len(td_hits)} unbraced \\times\\text{{--}} range(s) that render like multiplication by a negative number — brace as {{\\times}}\\text{{--}}")
        if DOUBLE_COUNT_CLAIM_RX.search(t):
            r.w("G39", f"{rel(tex)} claims 'not double counting' — verify headline denominator uses independent real outcome tables M_ind rather than nested/shared slices")
    if not pdf.exists():
        return
    info, pages, page_txt, raw_pages, backend = pdf_text(pdf)
    if not backend:
        r.w("G13", f"{rel(pdf)}: no PDF text extractor (PyMuPDF or poppler pdftotext) available — PDF page/heading checks SKIPPED, not passed")
        return
    full = "\f".join(page_txt)
    ref_page = imp_page = None
    for idx, ptxt in enumerate(raw_pages, 1):
        if imp_page is None and re.search(r"(?:^|\n)\s*(?:[A-Z0-9.]+\s+)?Impact Statement\s*\n", ptxt):
            imp_page = idx
        if imp_page is None and backend == "pdftotext" and re.search(r"\s{1,}Impact Statement[ \t]*\n", ptxt):
            imp_page = idx
        if ref_page is None and re.search(r"(?:^|\n)\s*(?:[IVX0-9.]+\s+)?References\s*\n", ptxt, re.I):
            ref_page = idx
    end_body = min([p for p in (imp_page, ref_page) if p] or [pages])
    r.i(f"{rel(pdf)} [{venue_kind}]: {pages} pages; Impact Statement starts p{imp_page}; References start p{ref_page} (text backend: {backend})")
    if venue_kind == "icml" and imp_page is None:
        r.e("G13", f"{rel(pdf)}: no 'Impact Statement' heading found in PDF (mandatory at ICML)")
    if venue_kind == "ieee_robotics":
        if pages > 8:
            r.e("G13", f"{rel(pdf)}: IROS/ICRA IEEE format exceeds 8 total pages ({pages} pages; refs count toward limit, no inline appendix)")
    else:
        if end_body and end_body > 9:
            r.e("G13", f"{rel(pdf)}: main body appears to run past page 8 (first of Impact/References on p{end_body})")
        elif end_body == 9:
            r.w("G13", f"{rel(pdf)}: Impact/References start on p9 — confirm main text ends on p8")
    body = "\n".join(page_txt[: max(1, end_body)])
    for rx, why in PDF_FORBIDDEN:
        hits = sorted(set(m.group(0) for m in re.finditer(rx, body)))
        hits = [h for h in hits if h not in ("e.g.", "i.e.")]
        if hits:
            r.w("G13", f"{rel(pdf)}: {why}: {', '.join(hits[:6])}{' …' if len(hits) > 6 else ''}")
    if re.search(r"ICML 2026|International Conference on Machine Learning 2026", info + full[:3000]):
        r.w("G13", f"{rel(pdf)}: PDF metadata/header still says ICML 2026")


# ---------------------------------------------------------------- code (G5, G6, G8, G20, G21)
def check_code(idir: Path, r: Report):
    for py in sorted(idir.rglob("*.py")):
        if any(part in ("__pycache__", "manuscript_neurips2027") for part in py.parts):
            continue
        txt = py.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()
        for ln, line in enumerate(lines, 1):
            if SELECTION_KEY_RX.search(line):
                r.w("G5", f"{rel(py)}:{ln} subset/panel selection sorted by an outcome-like key — not 'unbiased'; use full set or seeded random sampling")
            if INIT_REUSE_RX.search(line):
                r.w("G6", f"{rel(py)}:{ln} initial states indexed modulo len(inits) — check unique init states per seed (pseudo-replication)")
            if LOGPROB_MEAN_RX.search(line):
                r.e("G20", f"{rel(py)}:{ln} log-prob reduced with .mean over action dims — joint log-prob/KL must use .sum (KL shrinks by D^2, clip disabled)")
            if WIN_PATH_RX.search(line):
                r.w("G21", f"{rel(py)}:{ln} hard-coded Windows user path — clean-clone reproduction will fail")
            if AXIS_LOCK_RX.search(line):
                r.w("G8", f"{rel(py)}:{ln} single-axis zeroing / hard_lock detected — verify identical DoF across all baselines and Ours (tier1_harness.assert_arm_parity)")
        alphas = [float(a) for a in LORA_RX.findall(txt)]
        ranks = [int(x) for x in RANK_RX.findall(txt) if int(x) > 0]
        if alphas and ranks and max(alphas) / min(ranks) > 2.0:
            r.w("G8", f"{rel(py)} LoRA alpha/rank up to {max(alphas)/min(ranks):.0f}x — compare at alpha=rank with an LR sweep before calling the baseline weak")
        low_name = py.name.lower()
        if (
            (low_name.startswith("run_") or "gate0" in low_name or "probe" in low_name)
            and len(txt) > 15000
            and "tier1_harness" not in txt
            and "stage0_3d_runners" not in txt
        ):
            r.w("TOKEN", f"{rel(py)} ({len(txt)//1024} KB > 15 KB) does not import experiments/common/tier1_harness.py — reuse shared CRN/McNemar/Bootstrap/Gate0/t0-leakage harness to save Output Tokens")


def check_shell_wrappers(idir: Path, r: Report):
    """G34/G12: Static parity check between queue .sh launcher scripts and .py argparse defaults."""
    py_defaults: dict[str, dict[str, int]] = {}
    for py in sorted(idir.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        txt = py.read_text(encoding="utf-8", errors="replace")
        defs = {m.group(1): int(m.group(2)) for m in PY_ARGDEF_RX.finditer(txt)}
        if defs:
            py_defaults[py.name] = defs

    for shf in sorted(idir.rglob("*.sh")):
        stxt = shf.read_text(encoding="utf-8", errors="replace")
        if SH_PREC_FORBID_RX.search(stxt):
            r.e("G12", f"{rel(shf)} enables bf16/fp16 or allow_tf32=True — violates strict torch.float32 rule")
        referenced_pys = [pname for pname in py_defaults if pname in stxt]
        for m in SH_ARG_NUM_RX.finditer(stxt):
            flag, sh_val = m.group(1), int(m.group(2))
            for pname in referenced_pys:
                py_val = py_defaults[pname].get(flag)
                if py_val is not None and sh_val != py_val:
                    sev = r.w
                    sev(
                        "G34",
                        f"{rel(shf)} overrides --{flag} {sh_val} vs {pname} default={py_val} — verify launcher matches claimed protocol",
                    )


# ---------------------------------------------------------------- results JSON (G3, G1)
def walk_bools(obj, path="", out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if isinstance(v, bool) and v is False and BOOL_FLAG_RX.search(k):
                out.append(p)
            elif isinstance(v, (dict, list)):
                walk_bools(v, p, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            walk_bools(v, f"{path}[{i}]", out)
    return out


def collect_key_values(obj, key: str, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, (int, float)) and not isinstance(v, bool):
                out.add(v)
            elif isinstance(v, (dict, list)):
                collect_key_values(v, key, out)
    elif isinstance(obj, list):
        for v in obj[:500]:
            collect_key_values(v, key, out)


def check_results(idir: Path, r: Report, tex_paths: list[Path]):
    max_steps_vals: set = set()
    for js in sorted(idir.rglob("*.json")):
        if "results" not in js.parts and not js.parent.name.startswith("results"):
            continue
        try:
            d = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue
        falses = walk_bools(d)
        if falses:
            r.w("G3", f"{rel(js)} has False check flags: {', '.join(falses[:5])}{' …' if len(falses) > 5 else ''} — the paper may not claim 'all passed'")
        collect_key_values(d, "max_steps", max_steps_vals)
    if max_steps_vals and tex_paths:
        for tex in tex_paths:
            t = tex.read_text(encoding="utf-8", errors="replace")
            claimed = {int(x) for x in STEPCAP_TEX_RX.findall(t) if 20 <= int(x) <= 5000}
            if claimed and not (claimed & {int(v) for v in max_steps_vals}):
                r.w("G1", f"{rel(tex)} mentions step caps/horizons {sorted(claimed)} but result JSON max_steps = {sorted(max_steps_vals)} — verify every protocol constant against run config")
            elif claimed - {int(v) for v in max_steps_vals}:
                r.i(f"{rel(tex)} step-like constants {sorted(claimed)} vs JSON max_steps {sorted(max_steps_vals)} (manual check)")


# ---------------------------------------------------------------- audit_manifest.json (G24, G25, G20, G6)
def _metric_unit(key):
    field = key.split(".")[-1]
    if field.endswith("_pct"):
        return "pct"
    if field.endswith("_pp"):
        return "pp"
    if field in ("r", "rho", "tau") or field.startswith(("rho_", "tau_")):
        return "correlation"
    if field in ("exact_asymptotic_limit", "observed_mean_per_task_tau", "median"):
        return "scalar"
    if field.startswith("units_rejecting_") or field.isupper():
        return "count"
    return None


def _check_headline(h):
    keys = h.get("json_keys")
    path = (ROOT / h["json_path"]).resolve()
    path.relative_to(ROOT.resolve())
    raw = json.loads(path.read_text(encoding="utf-8"))
    roles = [k for k in ("baseline", "method") if k + "_sr" in h]
    if not roles or not isinstance(keys, dict):
        raise ValueError("missing declared metric or json_keys")
    units = h.get("json_units", {})
    unit = h.get("unit")
    seen = set()
    for role in roles:
        key = keys.get(role)
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"missing or reused json_keys.{role}")
        seen.add(key)
        val, declared = dotget(raw, key), h[role + "_sr"]
        inferred = _metric_unit(key)
        source_unit = units.get(role, inferred)
        if any(piece.startswith("-") and piece[1:].isdigit() for piece in key.split(".")):
            raise ValueError("negative array index")
        if role not in units and not inferred:
            raise ValueError(f"{role} needs an explicit json_units entry for {key}")
        unit = unit or source_unit
        if unit not in UNIT_BOUNDS or source_unit != unit or (inferred and inferred != unit):
            raise ValueError(f"{role} unit mismatch or unknown: {unit}/{source_unit}/{inferred}")
        low, high = UNIT_BOUNDS[unit]
        for v in (val, declared):
            if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
                raise ValueError(f"{role} invalid {unit}: {v!r}")
            if unit == "count" and int(v) != v:
                raise ValueError(f"{role} fractional count")
        tol = {"pct": 0.005, "pp": 0.005, "count": 0}.get(unit, 0.00005)
        if abs(val - declared) > tol:
            raise ValueError(f"declared {role}_sr={declared} but {key}={val} {unit}")
    if len(roles) == 2 and unit not in ("pct", "fraction"):
        raise ValueError("paired SR requires pct or fraction")
    return unit


def check_manifest(idir: Path, r: Report, required: bool):
    mp = idir / "audit_manifest.json"
    if not mp.exists():
        (r.e if required else r.w)("G24", f"{rel(idir)} has no audit_manifest.json (headline numbers + explosive/saturated guards, protocol §4)")
        return
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as ex:
        r.e("G24", f"{rel(mp)} unreadable: {ex}")
        return
    if not isinstance(m, dict):
        r.e("G1", f"{rel(mp)} expected manifest object")
        return
    if m.get("kl_reduction_mode") == "mean":
        r.e("G20", f"{rel(mp)} kl_reduction_mode == 'mean'")
    if m.get("deterministic_seed_invariance_verified") is False:
        r.e("G6", f"{rel(mp)} deterministic_seed_invariance_verified == false")
    if not isinstance(m.get("headlines"), list):
        r.e("G1", f"{rel(mp)} missing headlines list")
        return
    for h in m["headlines"]:
        if not isinstance(h, dict):
            r.e("G1", f"{rel(mp)} invalid headline")
            continue
        name = h.get("name", "?")
        b, x = h.get("baseline_sr"), h.get("method_sr")
        if "robodojo" in str(h.get("benchmark", "")).lower():
            r.e("G22", f"{rel(mp)} headline '{name}' uses RoboDojo (banned)")
        try:
            unit = _check_headline(h)
        except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError) as ex:
            r.e("G1", f"{rel(mp)} '{name}': cannot verify ({ex})")
            continue
        if b is None or x is None:
            continue
        if unit == "fraction":
            b, x = 100 * b, 100 * x
        explosive = (x - b >= EXPLOSIVE_DELTA_PP) or (b > 0 and x / b >= EXPLOSIVE_RATIO) or (b < WEAK_BASELINE_PP)
        if explosive and not (h.get("explosive_gain_cleared") and str(h.get("explosive_gain_checklist_note", "")).strip()):
            r.e("G24", f"{rel(mp)} '{name}': EXPLOSIVE_GAIN_HOLD ({b:.1f}% -> {x:.1f}%) — run the 7-step checklist and record it")
        elif explosive:
            r.w("G24", f"{rel(mp)} '{name}': explosive gain {b:.1f}% -> {x:.1f}% marked cleared — a second agent must re-check the note")
        if b >= SATURATED_PP and not (h.get("saturated_guard_cleared") and str(h.get("unsaturated_companion_benchmark", "")).strip()):
            r.e("G25", f"{rel(mp)} '{name}': baseline {b:.1f}% is a saturated benchmark — needs an unsaturated companion benchmark")
        n, uniq = h.get("n"), h.get("unique_init_states")
        if n and uniq and uniq < 0.5 * n:
            r.w("G6", f"{rel(mp)} '{name}': n={n} but only {uniq} unique initial states — report effective n, cluster CIs")


# ---------------------------------------------------------------- novelty_audit_log.json (G14/G15/G18/G40) & public data (G38)
# Core provenance: where each number comes from. Missing it is an ERROR once a manuscript depends on the dir.
G38_CORE = ("source_arxiv_id", "source_table_or_fig", "extracted_metric_col",
            "is_authors_primary_method", "n_real_provenance")
# Counting fields: needed for significance / independent counts. WARN here; the router blocks them for
# the final card and for writing (research_batch.preflight(final=True)).
G38_COUNTS = ("n_real", "n_proxy_rollouts", "omitted_sibling_cols", "truth_group")
G38_FIELDS = G38_CORE + G38_COUNTS


def _panels(node, path="$", inherited=None):
    """A parent's own keys and explicit defaults propagate to its rows. Never borrow from a sibling."""
    if isinstance(node, list):
        if not node:
            raise ValueError(f"{path}: empty panels")
        for i, child in enumerate(node):
            yield from _panels(child, f"{path}[{i}]", inherited)
    elif isinstance(node, dict):
        if not node:
            raise ValueError(f"{path}: empty panel")
        defaults = dict(inherited or {})
        if "defaults" in node:
            if not isinstance(node["defaults"], dict):
                raise ValueError(f"{path}: invalid defaults")
            defaults.update(node["defaults"])
        children = [k for k in ("tables", "panels", "rows", "tasks") if k in node]
        if children:
            defaults.update({k: v for k, v in node.items()
                             if k not in children and k not in ("defaults", "description", "note")})
            for k in children:
                group = node[k]
                if isinstance(group, dict):
                    if not group:
                        raise ValueError(f"{path}.{k}: empty")
                    for name, child in group.items():
                        yield from _panels(child, f"{path}.{k}.{name}", defaults)
                else:
                    yield from _panels(group, f"{path}.{k}", defaults)
        elif path == "$" and not any(k in node for k in G38_FIELDS):
            rows = [(k, v) for k, v in node.items() if k not in ("defaults", "description", "note")]
            if not rows:
                raise ValueError("no panels")
            for name, child in rows:
                yield from _panels(child, f"{path}.{name}", defaults)
        else:
            if not (set(node) - {"defaults"}):
                raise ValueError(f"{path}: missing panel")
            yield path, {**defaults, **node}
    else:
        raise ValueError(f"{path}: expected panel object")


def check_public_data_provenance(idir: Path, r: Report, strict: bool = False):
    groups, vectors, by_group = {}, {}, {}
    for js in sorted((idir / "data_public").rglob("*.json")):
        try:
            rows = list(_panels(json.loads(js.read_text(encoding="utf-8"))))
        except (ValueError, OSError) as exc:
            (r.e if strict else r.w)("G38", f"{rel(js)} {exc}")
            continue
        for key, row in rows:
            loc = f"{rel(js)}:{key}"
            bad = []
            for field in G38_FIELDS:
                v = row.get(field)
                if field in ("n_real", "n_proxy_rollouts"):
                    ok = type(v) is int and v > 0
                elif field == "is_authors_primary_method":
                    ok = type(v) is bool and (v or row.get("use") == "diagnostic")
                elif field == "omitted_sibling_cols":
                    ok = isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v)
                else:
                    ok = isinstance(v, str) and v.strip().lower() not in ("", "unknown", "?", "n/a")
                    if ok and field == "source_arxiv_id":
                        ok = bool(re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", v))
                if not ok:
                    bad.append(field)
            # A non-primary column that is not marked use=diagnostic is a usage problem, not missing provenance.
            secondary = "is_authors_primary_method" in bad and type(row.get("is_authors_primary_method")) is bool
            core = [f for f in bad if f in G38_CORE and not (secondary and f == "is_authors_primary_method")]
            if core:
                (r.e if strict else r.w)("G38", f"{loc} missing/invalid provenance {','.join(core)}")
            if secondary:
                r.w("G38", f"{loc} non-primary column must set use=diagnostic")
            counts = [f for f in bad if f not in G38_CORE]
            if counts:
                r.w("G38", f"{loc} missing/invalid counts {','.join(counts)}")
            if bad:
                continue
            group = row["truth_group"]
            identity = (row["source_arxiv_id"], row["n_real"])
            if groups.setdefault(group, identity) != identity:
                r.w("G39", f"{loc} inconsistent truth_group {group}")
            if "truth_vector" in row:
                vec = row["truth_vector"]
                if not isinstance(vec, list) or not vec or not all(
                        type(x) in (int, float) and math.isfinite(x) for x in vec):
                    r.w("G39", f"{loc} invalid truth_vector")
                elif by_group.setdefault(group, tuple(vec)) != tuple(vec):
                    r.w("G39", f"{loc} different truth vectors within {group}")
                elif vectors.setdefault(tuple(vec), group) != group:
                    r.w("G39", f"{loc} identical truth_vector split across groups")
    if groups:
        r.i(f"G39 distinct declared truth groups={len(groups)}")


def _ledger_freeze_lock_reason(idir: Path) -> str:
    if not LEDGER.is_file():
        return ""
    try:
        d = json.loads(LEDGER.read_text(encoding="utf-8"))
    except Exception:
        return ""
    target_rel = rel(idir).rstrip("/")
    vault_ids = {v.get("id") for v in d.get("sealed_vault", [])}
    for v in d.get("sealed_vault", []):
        for k in ("dir", "pdf_path", "tex_path"):
            val = str(v.get(k) or "").replace("\\", "/")
            if val and val.startswith(target_rel + "/"):
                return f"sealed_vault entry {v.get('id')}"
    for it in d.get("ideas", []):
        lvl = str(it.get("evidence_level") or "").upper()
        in_vault = it.get("id") in vault_ids
        if not (lvl.startswith(("L4", "L5")) or in_vault):
            continue
        for a in it.get("artifacts", []):
            ac = str(a).replace("\\", "/").rstrip("/")
            if ac == target_rel or ac.startswith(target_rel + "/"):
                return f"ledger {it.get('id')} at {lvl}" + (" (sealed_vault)" if in_vault else "")
    return ""


def check_novelty(idir: Path, r: Report, required: bool, require_freeze_stage: bool = False, has_manuscript: bool = False):
    lp = idir / "novelty_audit_log.json"
    if not lp.exists():
        (r.e if required else r.w)("G18", f"{rel(idir)} has no novelty_audit_log.json (dual-path collision search, protocol §1)")
        return
    try:
        raw = json.loads(lp.read_text(encoding="utf-8"))
    except Exception as ex:
        r.e("G18", f"{rel(lp)} unreadable: {ex}")
        return
    entries = raw if isinstance(raw, list) else raw.get("entries", [raw])
    last = entries[-1] if entries else {}
    cur_stage = last.get("stage")
    if cur_stage not in ("ideation", "gateA", "freeze", "pre_deadline"):
        r.e("G18", f"{rel(lp)} invalid stage {cur_stage!r}")
    freeze_reason = _ledger_freeze_lock_reason(idir) or ("--strict with manuscript_*/main.tex" if require_freeze_stage else "")
    if freeze_reason and cur_stage not in ("freeze", "pre_deadline"):
        r.e("G40", f"{rel(lp)} stage is {cur_stage!r} — MUST be 'freeze' or 'pre_deadline' for {freeze_reason}")
    elif has_manuscript and cur_stage not in ("freeze", "pre_deadline"):
        r.w("G40", f"{rel(lp)} stage is {cur_stage!r} while manuscript_*/main.tex exists — must refresh to 'freeze' or 'pre_deadline' before sealing (--strict blocks)")
    try:
        age = (dt.date.today() - dt.date.fromisoformat(str(last.get("date"))[:10])).days
    except Exception:
        age = 10**6
    if age > NOVELTY_MAX_AGE_DAYS:
        (r.e if (cur_stage in ("freeze", "pre_deadline") or bool(freeze_reason)) else r.w)("G14", f"{rel(lp)} last search is {age} days old")
    s = last.get("searchers", [])
    nq = sum(len(x.get("queries", [])) for x in s)
    if len(s) < NOVELTY_MIN_SEARCHERS or nq < NOVELTY_MIN_QUERIES:
        r.e("G18", f"{rel(lp)} needs >= {NOVELTY_MIN_SEARCHERS} independent searchers and >= {NOVELTY_MIN_QUERIES} queries (has {len(s)}/{nq})")
    def _is_concurrent_dec2026(h: dict) -> bool:
        """Exempt ONLY verifiable 2026-12 concurrent preprints; never bypass G14 when an earlier date/arXiv ID is present."""
        found_ym: tuple[int, int] | None = None
        for k in ("arxiv_id", "id", "url", "doi"):
            m = re.search(r"(?:^|[^0-9])(\d{2})(\d{2})\.\d{4,5}", str(h.get(k) or ""))
            if m:
                yy, mm = int(m.group(1)), int(m.group(2))
                if 1 <= mm <= 12:
                    found_ym = (2000 + yy, mm)
                    break
        if found_ym is None:
            for k in ("date", "published", "month"):
                m = re.search(r"(20\d{2})[-/.](\d{1,2})", str(h.get(k) or ""))
                if m:
                    yr, mo = int(m.group(1)), int(m.group(2))
                    if 1 <= mo <= 12:
                        found_ym = (yr, mo)
                        break
        if found_ym is None:
            y_s = str(h.get("year") or "").strip()
            m_s = str(h.get("month") or "").strip().lower()
            m_map = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                     "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12, "december": 12}
            if y_s.isdigit():
                mo_val = int(m_s) if m_s.isdigit() else m_map.get(m_s[:3], m_map.get(m_s, 0))
                if 1 <= mo_val <= 12:
                    found_ym = (int(y_s), mo_val)
        if found_ym is not None:
            return found_ym >= (2026, 12)
        return False

    for h in last.get("hits", []):
        if _is_concurrent_dec2026(h):
            continue
        if str(h.get("overlap_level")).lower() == "high" and not h.get("cited"):
            r.e("G14", f"{rel(lp)} uncited HIGH-overlap prior {h.get('arxiv_id')} {str(h.get('title', ''))[:60]}")
        if str(h.get("overlap_level")).lower() == "high" and not str(h.get("delta_boundary", "")).strip():
            r.e("G14", f"{rel(lp)} HIGH-overlap prior {h.get('arxiv_id')} lacks a written delta_boundary")
    if last.get("openreview_attribution_clean") is not True:
        r.e("G15", f"{rel(lp)} openreview_attribution_clean != true (idea provenance / reviewer credit)")
    if last.get("verdict") == "RED":
        r.e("G14", f"{rel(lp)} verdict RED — stop before spending GPU")


def manuscript_dirs(idir: Path) -> list[Path]:
    out = []
    for tex in idir.rglob("main.tex"):
        if "data" in tex.relative_to(idir).parts:
            continue
        if "neurips" in tex.parent.name and any(p.name.startswith("manuscript_icml") for p in idir.iterdir()):
            continue
        out.append(tex.parent)
    return sorted(set(out))


def audit_dir(idir: Path, strict: bool, stage: str = "confirm") -> Report:
    """Audit one experiment directory.

    stage:
      - 'probe': first Stage-0 probe before results exist; ONLY a missing audit_manifest.json
        (G24) is permitted here. All other strict checks (G5/G6/G8/G14/G20/G34, code, novelty) stay enforced.
      - 'tier1' / 'confirm': full strict check including mandatory audit_manifest.json.
    """
    r = Report(rel(idir))
    mdirs = manuscript_dirs(idir)
    for md in mdirs:
        check_manuscript(md, r)
    check_code(idir, r)
    check_shell_wrappers(idir, r)
    check_public_data_provenance(idir, r, strict=bool(mdirs))
    check_results(idir, r, [md / "main.tex" for md in mdirs if (md / "main.tex").exists()])
    manifest_required = (strict or bool(mdirs)) and not (stage == "probe" and not (idir / "audit_manifest.json").exists())
    check_manifest(idir, r, required=manifest_required)
    if stage == "probe" and not (idir / "audit_manifest.json").exists():
        # Suppress the G24 missing-manifest warning on first probe only; keep all other G24 errors if manifest exists.
        r.warns = [w for w in r.warns if not (w.startswith("[G24] ") and "has no audit_manifest.json" in w)]
    check_novelty(
        idir,
        r,
        required=strict or bool(mdirs),
        require_freeze_stage=bool(strict and mdirs),
        has_manuscript=bool(mdirs),
    )
    return r


def is_active_idea_entry(it: dict) -> bool:
    st = str(it.get("status") or "").strip()
    lvl = str(it.get("evidence_level") or "").upper().strip()
    if st in ACTIVE_STATUSES:
        return True
    if lvl.startswith(("L2", "L3", "L4", "L5")) and st not in INACTIVE_STATUSES:
        return True
    return False


def active_dirs() -> list[Path]:
    d = json.loads(LEDGER.read_text(encoding="utf-8"))
    out = []
    for it in d.get("ideas", []):
        if is_active_idea_entry(it):
            for a in it.get("artifacts", []):
                parts = str(a).replace("\\", "/").split("/")
                if len(parts) >= 2 and parts[0] in ("experiments", "ideas") and (ROOT / parts[0] / parts[1]).is_dir():
                    p = ROOT / parts[0] / parts[1]
                    if p not in out:
                        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--active", action="store_true", help="audit every active idea dir from the ledger")
    ap.add_argument("--strict", action="store_true", help="missing manifest/novelty log is an ERROR even without a manuscript")
    ap.add_argument("--stage", choices=("probe", "tier1", "confirm"), default="confirm",
                    help="stage-aware preflight: probe permits missing audit_manifest.json before first results exist")
    ap.add_argument("--json", help="write machine-readable report")
    a = ap.parse_args()
    targets = [Path(x).resolve() for x in a.dirs] + (active_dirs() if a.active else [])
    if not targets:
        ap.print_help()
        return 2
    reports = [audit_dir(t, a.strict, stage=a.stage) for t in targets]
    n_err = 0
    for r in reports:
        print(f"\n=== {r.target}: {len(r.errors)} ERROR / {len(r.warns)} WARN")
        for x in r.info:
            print("  info ", x)
        for x in r.errors:
            print("  ERROR", x)
        for x in r.warns:
            print("  WARN ", x)
        n_err += len(r.errors)
    if a.json:
        Path(a.json).write_text(json.dumps([r.__dict__ for r in reports], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nPREFLIGHT {'FAIL' if n_err else 'PASS'}: {n_err} error(s) across {len(reports)} dir(s)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
