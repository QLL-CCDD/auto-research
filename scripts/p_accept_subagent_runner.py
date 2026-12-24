#!/usr/bin/env python3
"""Standard resumable P-Accept host:subagent workflow runner (atomic per-task cache + restart resume).

Usage (via Antigravity `run_workflow(ScriptPath=..., Args={...})`):
  Args:
    - target (str, required): experiment dir relative to repo root, e.g. "experiments/bench04_wm_evaluator_audit"
    - out_dir (str, required): output dir (absolute or relative to repo root)
    - auth (str, required): --authorize-evaluate token "<ID>@<SHA256>"
    - venue (str, required): e.g. "ICML"
    - year (int/str, default 2027)
    - k (int/str, default 10)
    - permutations (int/str, default 3)
    - track (str, default "main"): "main" | "position"
    - lang (str, default "zh")
    - refs_dir (str, optional): pre-downloaded peer PDF dir
    - scratch_dir (str, optional): defaults to <out_dir>/.p_accept_subagent/workflow_cache
    - max_waves (int, default 8)
    - repo_root (str, optional): defaults to parent of scripts/
    - p_accept_exe (str, optional): defaults to ../P-Accept/.venv/Scripts/p-accept.exe

Also safe to import as a standard Python module for offline unit testing.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any


def default_repo_root() -> pathlib.Path:
    if "__file__" in globals():
        return pathlib.Path(__file__).resolve().parent.parent
    return pathlib.Path(r"C:\Users\33539\Desktop\auto\auto-research")


def default_p_accept_exe(repo_root: pathlib.Path) -> pathlib.Path:
    env_bin = (os.environ.get("P_ACCEPT_BIN") or "").strip()
    if env_bin:
        return pathlib.Path(env_bin)
    win = repo_root.parent / "P-Accept" / ".venv" / "Scripts" / "p-accept.exe"
    return win if win.is_file() else (repo_root.parent / "P-Accept" / ".venv" / "bin" / "p-accept")


def atomic_write_json(path: pathlib.Path, obj: Any, *, indent: int | None = None) -> None:
    """Atomically write UTF-8 (no BOM) JSON so server restarts or concurrent writers never leave truncated cache files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps(obj, ensure_ascii=False, indent=indent)
    try:
        tmp.write_text(payload, encoding="utf-8")
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def extract_json_obj(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", txt)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    s = txt.find("{")
    e = txt.rfind("}")
    if s != -1 and e != -1 and e > s:
        parsed = json.loads(txt[s : e + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from subagent output: {txt[:300]!r}")


def task_cache_path(scratch_base: pathlib.Path, stage: str, cache_key: str) -> pathlib.Path:
    safe_stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(stage or "wave")).strip("_") or "wave"
    ck_hash = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:24]
    return scratch_base / f"done_{safe_stage}" / f"{ck_hash}.json"


def load_cached_response(scratch_base: pathlib.Path, stage: str, cache_key: str) -> dict[str, Any] | None:
    fp = task_cache_path(scratch_base, stage, cache_key)
    if not fp.is_file():
        return None
    try:
        cached = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("cache_key") == cache_key and isinstance(cached.get("obj"), dict):
            return cached["obj"]
    except Exception:
        return None
    return None


def save_cached_response(scratch_base: pathlib.Path, stage: str, cache_key: str, obj: dict[str, Any]) -> pathlib.Path:
    fp = task_cache_path(scratch_base, stage, cache_key)
    atomic_write_json(fp, {"cache_key": cache_key, "stage": stage, "obj": obj})
    return fp


def chunk_prompt_text(full_txt: str, max_bytes: int = 36000) -> list[str]:
    """Split text into chunks strictly <= max_bytes in UTF-8 encoding, preferring newline boundaries."""
    if max_bytes < 4:
        raise ValueError("max_bytes must be >= 4")
    if len(full_txt.encode("utf-8")) <= max_bytes:
        return [full_txt]
    chunks: list[str] = []
    cur = full_txt
    while cur:
        if len(cur.encode("utf-8")) <= max_bytes:
            chunks.append(cur)
            break
        # Binary-search the largest character prefix whose UTF-8 byte length <= max_bytes
        lo, hi = 1, min(len(cur), max_bytes)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(cur[:mid].encode("utf-8")) <= max_bytes:
                lo = mid
            else:
                hi = mid - 1
        limit = lo
        # Prefer cutting at the last newline within [limit * 0.5, limit]
        min_nl = max(1, limit // 2)
        nl = cur.rfind("\n", min_nl, limit)
        cut = (nl + 1) if nl != -1 else limit
        chunks.append(cur[:cut])
        cur = cur[cut:]
    return chunks


def prepare_wave_items(
    tasks_path: pathlib.Path,
    scratch_base: pathlib.Path,
    wave_idx: int,
) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    stage = str(data.get("stage", f"wave{wave_idx}")) if isinstance(data, dict) else f"wave{wave_idx}"
    tasks = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
    wdir = scratch_base / f"w{wave_idx}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', stage)}"
    wdir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for i, t in enumerate(tasks):
        tid = t.get("task_id", f"t{i:02d}")
        ck = str(t.get("cache_key", tid))
        sys_p = t.get("system_prompt", "")
        usr_p = t.get("user_prompt", "")
        imgs = t.get("image_paths") or []
        full_txt = f"=== SYSTEM INSTRUCTIONS ===\n{sys_p}\n\n=== TASK INPUT ===\n{usr_p}\n"
        parts = chunk_prompt_text(full_txt, max_bytes=36000)
        part_files: list[str] = []
        if len(parts) == 1:
            fp = wdir / f"item_{i:02d}.txt"
            fp.write_text(parts[0], encoding="utf-8")
            part_files.append(str(fp))
        else:
            for ci, ch in enumerate(parts, 1):
                fp = wdir / f"item_{i:02d}_p{ci}.txt"
                fp.write_text(ch, encoding="utf-8")
                part_files.append(str(fp))
        blind_imgs: list[str] = []
        for j, img_src in enumerate(imgs):
            src = pathlib.Path(img_src)
            if src.is_file():
                dst = wdir / f"item_{i:02d}_img{j + 1}{src.suffix}"
                shutil.copy2(src, dst)
                blind_imgs.append(str(dst))
        items.append({
            "idx": i,
            "stage": stage,
            "task_id": tid,
            "cache_key": ck,
            "part_files": part_files,
            "blind_imgs": blind_imgs,
        })
    return stage, items


def build_eval_cmd(
    repo_root: pathlib.Path,
    *,
    target: str,
    auth: str,
    venue: str,
    year: int | str,
    k: int | str,
    permutations: int | str,
    track: str,
    lang: str,
    out_dir: pathlib.Path,
    refs_dir: pathlib.Path | None = None,
    python_exe: str | None = None,
) -> list[str]:
    cmd = [
        python_exe or sys.executable,
        "-X",
        "utf-8",
        str(repo_root / "scripts" / "run_p_accept_gate.py"),
        "evaluate",
        str(target),
        "--authorize-evaluate",
        str(auth),
        "--venue",
        str(venue),
        "--year",
        str(year),
        "--k",
        str(k),
        "--permutations",
        str(permutations),
        "--track",
        str(track),
        "--lang",
        str(lang),
        "--out-dir",
        str(out_dir),
    ]
    if refs_dir is not None:
        cmd.extend(["--refs-dir", str(refs_dir)])
    return cmd


async def execute_resumable_workflow(
    wf_args: dict[str, Any],
    *,
    agent: Any,
    parallel: Any,
    phase: Any = None,
    log: Any = None,
    eval_runner: Any = None,
    submit_runner: Any = None,
) -> dict[str, Any]:
    """Execute multi-wave P-Accept host:subagent blind evaluation with atomic per-task cache & restart resume."""
    _phase = phase or (lambda _name: None)
    _log = log or (lambda *_a: None)
    repo = pathlib.Path(wf_args.get("repo_root") or default_repo_root()).resolve()
    p_accept_exe = str(wf_args.get("p_accept_exe") or default_p_accept_exe(repo))
    target = str(wf_args["target"])
    raw_out = pathlib.Path(wf_args["out_dir"])
    out_dir = raw_out if raw_out.is_absolute() else (repo / raw_out)
    refs_dir = pathlib.Path(wf_args["refs_dir"]) if wf_args.get("refs_dir") else None
    venue = str(wf_args["venue"])
    year = str(wf_args.get("year", 2027))
    k = str(wf_args.get("k", 10))
    perms = str(wf_args.get("permutations", 3))
    track = str(wf_args.get("track", "main"))
    lang = str(wf_args.get("lang", "zh"))
    auth = str(wf_args["auth"])
    max_waves = int(wf_args.get("max_waves", 8))

    sub_dir = out_dir / ".p_accept_subagent"
    tasks_path = sub_dir / "tasks.json"
    resp_path = sub_dir / "responses.json"
    scratch = pathlib.Path(wf_args["scratch_dir"]) if wf_args.get("scratch_dir") else (sub_dir / "workflow_cache")
    scratch.mkdir(parents=True, exist_ok=True)

    def _default_eval() -> tuple[int, str, str]:
        env = os.environ.copy()
        env["AUTO_RESEARCH_MODE"] = "write"
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = build_eval_cmd(
            repo,
            target=target,
            auth=auth,
            venue=venue,
            year=year,
            k=k,
            permutations=perms,
            track=track,
            lang=lang,
            out_dir=out_dir,
            refs_dir=refs_dir,
        )
        proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return proc.returncode, proc.stdout, proc.stderr

    def _default_submit(t_path: pathlib.Path, r_path: pathlib.Path) -> tuple[int, str, str]:
        proc = subprocess.run(
            [p_accept_exe, "submit-subagent-results", "--tasks", str(t_path), "--responses", str(r_path)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode, proc.stdout, proc.stderr

    run_eval = eval_runner or _default_eval
    run_submit = submit_runner or _default_submit

    async def _solve_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        cached = load_cached_response(scratch, item["stage"], item["cache_key"])
        if cached is not None:
            return item["cache_key"], cached

        file_lines = "\n".join(f"- {p}" for p in item["part_files"] + item["blind_imgs"])
        prompt = (
            "You are an offline, strictly blinded academic paper reviewer executing an isolated evaluation task.\n"
            "STRICT RULES:\n"
            "1. Read ONLY the exact files listed below using `read_file` (do NOT read any other files, do NOT search the web).\n"
            "2. Follow the SYSTEM INSTRUCTIONS and TASK INPUT inside those files verbatim, incorporating visual inspection of any attached blinded montage images.\n"
            "3. Call `finish` with ONLY a single valid JSON object string matching the exact schema requested in the instructions (no markdown prose outside the JSON). Keep your JSON content in English.\n\n"
            f"Files to read in parallel:\n{file_lines}"
        )
        role = f"Blind {item['stage']} #{item['idx'] + 1:02d}"
        raw = await agent(prompt, schema={"type": "string"}, role=role, type_name="research", model="inherit")
        try:
            obj = extract_json_obj(raw)
        except Exception:
            raw2 = await agent(
                prompt + "\n\nCRITICAL: Your previous output failed JSON parsing. Return ONLY raw valid JSON starting with '{' and ending with '}'.",
                schema={"type": "string"},
                role=f"{role} retry",
                type_name="research",
                model="inherit",
            )
            obj = extract_json_obj(raw2)
        save_cached_response(scratch, item["stage"], item["cache_key"], obj)
        return item["cache_key"], obj

    _phase(f"P-Accept {venue} {year} K={k} ({track})")
    report_md = out_dir / f"p_accept_{venue.lower()}{year}_{lang}.md"
    total_cached = 0
    total_executed = 0

    def _existing_report_is_compliant(md_path: pathlib.Path) -> bool:
        if not md_path.is_file() or md_path.stat().st_size == 0:
            return False
        for cand in (
            md_path.with_suffix(".json"),
            out_dir / f"p_accept_{venue.lower()}{year}.json",
            out_dir / "result.json",
        ):
            if cand.is_file():
                try:
                    jobj = json.loads(cand.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    return False
                if isinstance(jobj, dict) and isinstance(jobj.get("protocol_audit"), dict):
                    if jobj["protocol_audit"].get("compliant") is not True:
                        return False
        return True

    for wave in range(1, max_waves + 1):
        if report_md.is_file():
            if _existing_report_is_compliant(report_md):
                _log(f"Report already generated and compliant: {report_md}")
                break
            raise RuntimeError(f"Existing report failed protocol compliance check: {report_md}")
        if not tasks_path.is_file():
            rc, so, se = run_eval()
            _log(f"Wave {wave} eval rc={rc}")
            if rc == 0 and report_md.is_file():
                _log("COMPLETED ON INITIAL CALL")
                break
            if not tasks_path.is_file():
                raise RuntimeError(f"Expected tasks.json after eval (rc={rc}):\nSTDOUT:\n{so[-1500:]}\nSTDERR:\n{se[-1000:]}")
        stage, items = prepare_wave_items(tasks_path, scratch, wave)
        cached_cnt = sum(1 for it in items if load_cached_response(scratch, it["stage"], it["cache_key"]) is not None)
        total_cached += cached_cnt
        total_executed += len(items) - cached_cnt
        _phase(f"Wave {wave}: {stage} ({len(items)} tasks, {cached_cnt} cached)")
        _log(f"Resuming {stage}: {len(items)} tasks ({cached_cnt} cache hits, {len(items) - cached_cnt} to run)...")
        pairs = await parallel(items, _solve_one)
        merged = {ck: obj for ck, obj in pairs}
        atomic_write_json(resp_path, merged, indent=2)
        s_rc, s_so, s_se = run_submit(tasks_path, resp_path)
        if s_rc != 0:
            raise RuntimeError(f"submit-subagent-results failed: {s_so}\n{s_se}")
        _log(f"Submitted {len(merged)} responses for {stage}: {s_so.strip()}")
        tasks_path.unlink(missing_ok=True)
        rc, so, se = run_eval()
        _log(f"Advanced after {stage}: rc={rc}")
        if rc == 0 and report_md.is_file():
            _log(f"SUCCESS: report written to {report_md}")
            break
        if not tasks_path.is_file():
            raise RuntimeError(f"Unexpected exit rc={rc} without tasks.json or report:\nSTDOUT:\n{so[-2000:]}\nSTDERR:\n{se[-1000:]}")

    if not report_md.is_file():
        raise RuntimeError("Workflow loop ended without producing report!")
    head = "\n".join(report_md.read_text(encoding="utf-8").splitlines()[:65])
    return {"report_md": str(report_md), "cache_hits": total_cached, "executed": total_executed, "head": head}

