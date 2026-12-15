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
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_P_ACCEPT_ROOT = ROOT.parent / "P-Accept"
LOW_SIM_THRESHOLD = 0.20
POSITION_TITLE_RX = re.compile(r"(?:^|\b)position\s*:|\bposition\s+paper\b", re.I)
BENCH_META_TITLE_RX = re.compile(r"\b(?:benchmark(?:ing)?|meta[- ]audit|evaluation\s+protocol|evalcard|leaderboard)\b", re.I)


def detect_manuscript_track(cand: Path, idea_dir: Path | None, requested_track: str = "auto") -> str:
    req = (requested_track or "auto").strip().lower()
    if req in ("position", "main"):
        return req
    path_blob = f"{cand.as_posix()} {idea_dir.as_posix() if idea_dir else ''}".lower()
    if "position" in path_blob:
        return "position"
    for probe in (cand if cand.suffix.lower() in (".tex", ".md") else cand.with_name("main.tex"),):
        if probe.is_file():
            head = probe.read_text(encoding="utf-8", errors="replace")[:4000]
            if POSITION_TITLE_RX.search(head):
                return "position"
    return "main"


def audit_g40_anchor_track_and_sim(
    track: str,
    anchor_titles: list[str],
    mean_sim: float | None,
    k_target: int = 10,
) -> dict:
    total = len(anchor_titles)
    pos_cnt = sum(1 for t in anchor_titles if POSITION_TITLE_RX.search(t))
    bench_or_pos_cnt = sum(1 for t in anchor_titles if POSITION_TITLE_RX.search(t) or BENCH_META_TITLE_RX.search(t))
    same_track_cnt = pos_cnt if track == "position" else (total - pos_cnt)
    same_track_ratio = (same_track_cnt / total) if total > 0 else None
    low_sim = (mean_sim is not None) and (float(mean_sim) < LOW_SIM_THRESHOLD)
    min_pos_needed = min(5, max(1, k_target // 2))
    cross_track_mismatch = (track == "position") and (total > 0) and (pos_cnt < min_pos_needed)
    warns: list[str] = []
    if low_sim:
        warns.append(
            f"[G40 WARN — LOW SIMILARITY INFLATION] mean_sim={float(mean_sim):.3f} < {LOW_SIM_THRESHOLD:.2f}: "
            "anchor pool is weakly matched to manuscript topic; raw P(Accept) risks +10~15 pp upward inflation!"
        )
    if cross_track_mismatch:
        warns.append(
            f"[G40 WARN — CROSS-TRACK ANCHOR MISMATCH] track='position' but only {pos_cnt}/{total} explicit Position anchors "
            f"(+{bench_or_pos_cnt - pos_cnt} benchmark/eval papers; required >={min_pos_needed} Position anchors): "
            "Main-Track technical anchors cause severe Position P(Accept) inflation (PR #5 BENCH-04 71.6% post-mortem)!"
        )
    return {
        "track": track,
        "anchors_inspected": total,
        "explicit_position_anchors": pos_cnt,
        "position_or_benchmark_anchors": bench_or_pos_cnt,
        "same_track_ratio": round(same_track_ratio, 3) if same_track_ratio is not None else None,
        "mean_topic_similarity": round(float(mean_sim), 4) if mean_sim is not None else None,
        "low_similarity_warning": bool(low_sim),
        "cross_track_warning": bool(cross_track_mismatch),
        "warnings": warns,
    }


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
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            return proc.returncode

        item_rx = re.compile(r"^\s*\d+\s+([0-9.]+)\s+\S+\s+(.+)$")
        sims: list[float] = []
        titles: list[str] = []
        for ln in (proc.stdout or "").splitlines():
            m = item_rx.match(ln)
            if m:
                sims.append(float(m.group(1)))
                titles.append(m.group(2).strip())
        if titles:
            k_slice = max(1, min(len(titles), int(args.k)))
            mean_k_sim = sum(sims[:k_slice]) / k_slice
            eff_track = detect_manuscript_track(
                Path(args.target) if args.target else cand_arg,
                None,
                getattr(args, "track", "auto"),
            )
            g40 = audit_g40_anchor_track_and_sim(eff_track, titles[:k_slice], mean_k_sim, k_target=int(args.k))
            print(
                f"[G40 Peer-Pool Audit] track={eff_track} | top-{k_slice} mean_sim={mean_k_sim:.3f} | "
                f"position_anchors={g40['explicit_position_anchors']}/{k_slice} (pos+bench={g40['position_or_benchmark_anchors']}/{k_slice})"
            )
            for w in g40["warnings"]:
                print(w, file=sys.stderr)
            if getattr(args, "strict_track", False) and (g40["cross_track_warning"] or g40["low_similarity_warning"]):
                return 3
        return 0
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
                "Fix all paper-vs-code/JSON errors first (G1-G30) before running P-Accept blind peer ranking.",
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
    # Include the manuscript, track and evaluation protocol in the cache key.
    eval_key = hashlib.sha256(json.dumps([args.authorize_evaluate, args.track, cmd[4:]]).encode()).hexdigest()
    out_json = out_pdf.with_suffix(".json")
    if out_json.exists():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if cached.get("evaluation_key") != eval_key or not out_pdf.exists():
            print("Different or incomplete receipt: use a new --out-dir", file=sys.stderr)
            return 2
        print("REUSE_EVALUATION", eval_key)
    else:
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            return rc
        if not out_json.exists() or not out_pdf.exists():
            print("Missing review report or protocol receipt", file=sys.stderr)
            return 2
    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        receipt = payload.get("protocol_audit") or payload.get("protocol_receipt") or {}
        if not receipt.get("compliant"):
            print(
                f"[G31 FAIL] Protocol Compliance Receipt is NOT standard-compliant: {receipt.get('deviations')}",
                file=sys.stderr,
            )
            return 2

        eff_track = detect_manuscript_track(cand, idea_dir, getattr(args, "track", "auto"))
        raw_mean_sim = receipt.get("mean_topic_similarity")
        mean_sim = float(raw_mean_sim) if raw_mean_sim is not None else None
        anchor_titles: list[str] = []
        for key in ("references", "peers", "anchors", "reference_papers"):
            arr = payload.get(key) or receipt.get(key)
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, dict) and item.get("title"):
                        anchor_titles.append(str(item["title"]))
                    elif isinstance(item, str):
                        anchor_titles.append(item)
                if anchor_titles:
                    break
        if not anchor_titles and refs_dir.is_dir():
            anchor_titles = [p.stem.replace("_", " ") for p in sorted(refs_dir.glob("*.pdf"))]

        g40 = audit_g40_anchor_track_and_sim(eff_track, anchor_titles, mean_sim, k_target=int(args.k))
        payload["evaluation_key"] = eval_key
        payload["g40_track_audit"] = g40
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print(
            f"[G31 PASS] {receipt.get('status_label')} | track={eff_track} | K={receipt.get('k_refs')} | "
            f"M={receipt.get('permutations')} | mean_sim={mean_sim} | "
            f"pos_anchors={g40['explicit_position_anchors']}/{g40['anchors_inspected']} | report={out_pdf}"
        )
        for w in g40["warnings"]:
            print(w, file=sys.stderr)
        if getattr(args, "strict_track", False) and (g40["cross_track_warning"] or g40["low_similarity_warning"]):
            return 3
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
    sp.add_argument("--track", default="auto", choices=("auto", "main", "position"), help="G40 track anchor parity check")
    sp.add_argument("--strict-track", action="store_true", help="Exit 3 on G40 cross-track mismatch or mean_sim < 0.20")

    ev = sub.add_parser("evaluate", help="Run audit_preflight (G1-G41) then P-Accept blind evaluation (G31/G40)")
    ev.add_argument("target", help="Experiment dir (e.g. experiments/w207_rl_anatomy) or manuscript PDF/MD")
    ev.add_argument("--authorize-evaluate", metavar="IDEA_ID@MANUSCRIPT_SHA256")
    ev.add_argument("--venue", default="ICML")
    ev.add_argument("--year", type=int, default=2027)
    ev.add_argument("--k", type=int, default=10)
    ev.add_argument("--permutations", type=int, default=3)
    ev.add_argument("--model", default="auto")
    ev.add_argument("--lang", default="zh", choices=("zh", "en"))
    ev.add_argument("--track", default="auto", choices=("auto", "main", "position"), help="G40 track anchor parity check")
    ev.add_argument("--strict-track", action="store_true", help="Exit 3 on G40 cross-track mismatch or mean_sim < 0.20")
    ev.add_argument("--refs-dir", help="Directory for prior-year reference PDFs")
    ev.add_argument("--out-dir", help="Output folder for PDF/MD/JSON review report")
    ev.add_argument("--skip-preflight", action="store_true", help=argparse.SUPPRESS)

    args, extra = ap.parse_known_args()
    if args.subcmd == "evaluate":
        if extra or args.skip_preflight:
            ap.error("full evaluation cannot skip preflight or override the authorized target")
        if os.environ.get("AUTO_RESEARCH_MODE") != "write" or not args.authorize_evaluate:
            ap.error("full evaluation requires explicit write scope and --authorize-evaluate")
        cand, folder = resolve_candidate_file(Path(args.target), require_pdf=True, venue=args.venue)
        if folder is None or folder.parent not in (ROOT / "experiments", ROOT / "ideas") or not cand.resolve().is_relative_to(folder.resolve()):
            ap.error("cannot bind candidate to an experiment")
        manifest = json.loads((folder / "audit_manifest.json").read_text(encoding="utf-8"))
        iid = manifest.get("idea_id") or folder.name
        expected = f"{iid}@{hashlib.sha256(cand.read_bytes()).hexdigest()}"
        if args.authorize_evaluate != expected:
            ap.error("authorization does not match this idea and manuscript")
        args.target = str(cand)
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
