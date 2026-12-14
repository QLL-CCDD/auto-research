#!/usr/bin/env python3
"""
run_p_accept_gate.py — Bridge between auto-research v4.0 forensic gates (G1-G30) and the P-Accept v3.0
peer-anchored blind acceptance verifier plugin (G31/G32).

Capabilities:
  1. `presets`      : List the 33 bundled conference catalogs (52,739 verified accepted papers, incl. ICML 2026 = 6,341).
  2. `search-peers` : Fast TF-IDF subfield collision & benchmark peer search against official accepted catalogs
                      (accepts either an `experiments/<dir>` folder or a `.pdf`/`.md`/`.tex` file).
  3. `evaluate`     : Run `scripts/audit_preflight.py` FIRST (enforcing paper == code == JSON truth before blind review),
                      then launch `p-accept evaluate` under the strict Standard Protocol (`K>=10`, `M>=3`, `v2`, `--lang zh`),
                      and verify the tamper-visible Protocol Compliance Receipt (`compliant == true`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_P_ACCEPT_ROOT = ROOT.parent / "P-Accept"


def find_p_accept_exe() -> Path:
    env_bin = os.environ.get("P_ACCEPT_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    candidates = [
        DEFAULT_P_ACCEPT_ROOT / ".venv" / "Scripts" / "p-accept.exe",
        DEFAULT_P_ACCEPT_ROOT / ".venv" / "bin" / "p-accept",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"P-Accept CLI not found under {DEFAULT_P_ACCEPT_ROOT / '.venv'}. "
        "Install with: python -m venv ../P-Accept/.venv && ../P-Accept/.venv/Scripts/pip install -e ../P-Accept"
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


def resolve_candidate_file(target: Path, require_pdf: bool, venue: str = "") -> tuple[Path, Path | None]:
    """Resolve an idea directory or file path into (candidate_file, idea_dir_if_inside_repo)."""
    p = target if target.is_absolute() else (ROOT / target)
    if not p.exists():
        p = Path(target).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Target not found: {target}")

    if p.is_file():
        if require_pdf and p.suffix.lower() not in (".pdf", ".md"):
            raise ValueError(f"P-Accept evaluate requires a .pdf or .md manuscript, got: {p}")
        idea_dir = None
        for parent in p.parents:
            if parent.parent in (ROOT / "experiments", ROOT / "ideas"):
                idea_dir = parent
                break
        return p, idea_dir

    # Directory passed: prefer manuscript folder matching the requested venue (e.g. manuscript_rss2027 / manuscript_iros2027 / manuscript_icml2027)
    vtag = venue.strip().lower()
    pdfs = sorted(
        (
            x
            for x in p.rglob("main.pdf")
            if "data" not in x.relative_to(p).parts and "neurips" not in x.parent.name.lower()
        ),
        key=lambda x: (0 if (vtag and vtag in x.parent.name.lower()) else 1, str(x)),
    )
    if pdfs:
        return pdfs[0], p
    if require_pdf:
        raise FileNotFoundError(f"No manuscript main.pdf found under {p}")

    # Fallback for Stage N0 peer search before PDF compilation: main.tex or SUMMARY.md / README.md
    for pat in ("**/main.tex", "SUMMARY.md", "README.md"):
        hits = [x for x in sorted(p.glob(pat)) if "data" not in x.relative_to(p).parts]
        if hits:
            return hits[0], p
    raise FileNotFoundError(f"No main.pdf, main.tex, or SUMMARY.md found under {p}")


def cmd_presets(exe: Path, extra: list[str]) -> int:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.call([str(exe), "presets", *extra], env=env)


def cmd_search_peers(args: argparse.Namespace, exe: Path, extra: list[str]) -> int:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    apply_windows_proxy_env(env)

    tmp_md: Path | None = None
    if getattr(args, "title", None) or getattr(args, "abstract", None):
        fd, tmp_name = tempfile.mkstemp(suffix=".md", prefix="p_accept_query_")
        os.close(fd)
        tmp_md = Path(tmp_name)
        title_txt = (args.title or "").strip()
        abs_txt = (args.abstract or "").strip()
        tmp_md.write_text(f"# {title_txt}\n\n{abs_txt}\n", encoding="utf-8")
        cand_arg = tmp_md
    elif args.target:
        cand, _ = resolve_candidate_file(Path(args.target), require_pdf=False, venue=args.venue)
        cand_arg = cand
        if cand.suffix.lower() == ".tex":
            # Convert TeX text cleanly to a temporary .md snippet so p-accept search-peers can TF-IDF match it
            fd, tmp_name = tempfile.mkstemp(suffix=".md", prefix="p_accept_query_")
            os.close(fd)
            tmp_md = Path(tmp_name)
            tmp_md.write_text(cand.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            cand_arg = tmp_md
    else:
        print("Error: search-peers requires either a target path or --title / --abstract.", file=sys.stderr)
        return 2

    try:
        cmd = [
            str(exe),
            "search-peers",
            "--candidate",
            str(cand_arg),
            "--venue",
            args.venue,
            "--year",
            str(args.year),
            "--top",
            str(args.top),
            *extra,
        ]
        if args.download_dir:
            cmd.extend(["--download-dir", str(args.download_dir), "--k", str(args.k)])
        return subprocess.call(cmd, env=env)
    finally:
        if tmp_md and tmp_md.exists():
            tmp_md.unlink(missing_ok=True)


def cmd_evaluate(args: argparse.Namespace, exe: Path, extra: list[str]) -> int:
    cand, idea_dir = resolve_candidate_file(Path(args.target), require_pdf=True, venue=args.venue)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    apply_windows_proxy_env(env)

    if idea_dir is not None and not args.skip_preflight:
        print(f"[G31 Gate] Step 0: Running forensic truth preflight on {idea_dir.relative_to(ROOT).as_posix()} ...")
        pf = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "audit_preflight.py"), str(idea_dir)],
            env=env,
        )
        if pf.returncode != 0:
            print(
                "\n[G31 BLOCKED] audit_preflight.py reported forensic ERRORs. "
                "Fix all paper-vs-code/JSON errors first (G1-G30) before running P-Accept blind peer ranking "
                "(or pass --skip-preflight ONLY for diagnostic dry runs).",
                file=sys.stderr,
            )
            return 1

    out_dir = Path(args.out_dir) if args.out_dir else ((idea_dir or cand.parent) / "p_accept_review")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"p_accept_{args.venue.lower()}{args.year}_{args.lang}.pdf"
    refs_dir = Path(args.refs_dir) if args.refs_dir else (ROOT.parent / ".cache" / "p_accept_refs" / f"{args.venue}_{args.year - 1}")

    cmd = [
        str(exe),
        "evaluate",
        "--candidate",
        str(cand),
        "--refs-dir",
        str(refs_dir),
        "--venue",
        args.venue,
        "--year",
        str(args.year),
        "--k",
        str(args.k),
        "--permutations",
        str(args.permutations),
        "--model",
        args.model,
        "--lang",
        args.lang,
        "--out",
        str(out_pdf),
        *extra,
    ]
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        return rc

    out_json = out_pdf.with_suffix(".json")
    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        receipt = payload.get("protocol_audit") or payload.get("protocol_receipt") or {}
        if not receipt.get("compliant"):
            print(
                f"[G31 FAIL] Protocol Compliance Receipt is NOT standard-compliant: {receipt.get('deviations')}",
                file=sys.stderr,
            )
            return 2
        print(
            f"[G31 PASS] {receipt.get('status_label')} | K={receipt.get('k_refs')} | "
            f"M={receipt.get('permutations')} | mean_sim={receipt.get('mean_topic_similarity')} | "
            f"report={out_pdf}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("presets", help="List bundled P-Accept conference catalogs (52,739 accepted papers)")

    sp = sub.add_parser("search-peers", help="Search same-field prior-year accepted papers in official presets")
    sp.add_argument("target", nargs="?", help="Experiment dir (e.g. experiments/w207_rl_anatomy) or PDF/MD/TEX path")
    sp.add_argument("--title", help="Inline idea title for 0-directory fast peer scan")
    sp.add_argument("--abstract", help="Inline idea summary/keywords for 0-directory fast peer scan")
    sp.add_argument("--venue", default="ICML")
    sp.add_argument("--year", type=int, default=2027)
    sp.add_argument("--top", type=int, default=15)
    sp.add_argument("--download-dir", help="Optional folder to download top-K verified open-access PDFs")
    sp.add_argument("--k", type=int, default=10)

    ev = sub.add_parser("evaluate", help="Run audit_preflight (G1-G30) then P-Accept blind evaluation (G31)")
    ev.add_argument("target", help="Experiment dir (e.g. experiments/w207_rl_anatomy) or manuscript PDF/MD")
    ev.add_argument("--venue", default="ICML")
    ev.add_argument("--year", type=int, default=2027)
    ev.add_argument("--k", type=int, default=10)
    ev.add_argument("--permutations", type=int, default=3)
    ev.add_argument("--model", default="auto")
    ev.add_argument("--lang", default="zh", choices=("zh", "en"))
    ev.add_argument("--refs-dir", help="Directory for prior-year reference PDFs")
    ev.add_argument("--out-dir", help="Output folder for PDF/MD/JSON review report")
    ev.add_argument("--skip-preflight", action="store_true", help="Skip audit_preflight.py check (diagnostic only)")

    args, extra = ap.parse_known_args()
    exe = find_p_accept_exe()
    if args.subcmd == "presets":
        return cmd_presets(exe, extra)
    if args.subcmd == "search-peers":
        return cmd_search_peers(args, exe, extra)
    if args.subcmd == "evaluate":
        return cmd_evaluate(args, exe, extra)
    return 2


if __name__ == "__main__":
    sys.exit(main())
