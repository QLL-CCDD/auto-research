#!/usr/bin/env python3
"""Git-branch dispatch, zero-LLM wait, cancel, and verified harvest for remote Colab (g1).

Protocol (shared with remote g1 runner; does NOT touch local CDP run_remote_experiment.py):
  - Submit : parent = <source_sha> (40-char pushed commit on clean worktree), adds one commit
             containing ONLY `colab_bridge/jobs/<job_id>/job.json`, pushed to `colab-jobs/<job_id>`.
  - Cancel : appends one commit adding `colab_bridge/jobs/<job_id>/CANCEL` to `colab-jobs/<job_id>`.
  - Wait   : zero LLM tokens; polls `git ls-remote <remote> refs/heads/colab-results/<job_id>`
             every 60s (configurable), returns 0 when present or 3 on timeout without deleting anything.
  - Collect: fetches `colab-jobs/<job_id>` and `colab-results/<job_id>`, verifies boundary paths,
             absence of CANCEL, `status.json` (`job_id`, `source_sha`, `status == "completed"`),
             all declared `artifacts`, and `done_criteria` (`file` + `require_keys`), then copies
             `artifacts` into `<experiment_dir>/results/` and preserves `status.json` (plus logs)
             under `<experiment_dir>/results/colab_remote/<job_id>/`. A completed receipt must name the
             card (`requested_gpu`, `actual_gpu`, `fallback_used`) and it must be an allowed tier.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = HERE.parents[1].resolve()
if not (DEFAULT_REPO_ROOT / "scripts/audit_preflight.py").is_file():
    DEFAULT_REPO_ROOT = (HERE.parent / "auto-research").resolve()
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DEFAULT_AUTHOR_NAME = "Lei Qian"
DEFAULT_AUTHOR_EMAIL = "qlei34151@gmail.com"


def _invalid_number(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _parse_json_bytes(raw: bytes, label: str) -> Any:
    if raw.startswith(b"\xef\xbb\xbf") or raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError(f"BOM is forbidden in JSON ({label})")
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_invalid_number)
    except Exception as exc:
        raise ValueError(f"invalid UTF-8 JSON in {label}: {exc}") from exc


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class DispatchUnavailable(RuntimeError):
    """Only fixed reason codes may cross the worker/log boundary."""


def preflight_dispatch(repo: Path, remote: str, job_id: str, *, stage_source: bool) -> None:
    """Check non-interactive receive-pack access without creating refs. Server hooks may still reject a real push."""
    job_id = _validate_job_id(job_id)
    refs = [f"refs/heads/colab-jobs/{job_id}"]
    if stage_source:
        refs.append(f"refs/heads/colab-src/{job_id}")
    try:
        # The read-only bridge borrows objects and has no checked out HEAD of its own.
        head = _plain_git(repo, ["rev-parse", "--verify", "HEAD^{commit}"])
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            raise DispatchUnavailable("LOCAL_HEAD_UNKNOWN")
        proc = _git(repo, ["push", "--dry-run", "--porcelain", "--no-follow-tags", remote,
                           *(f"{head}:{ref}" for ref in refs)], remote_op=True, timeout=30, check=False,
                    extra_env={"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"})
    except (OSError, subprocess.SubprocessError, RuntimeError):
        raise DispatchUnavailable("PUSH_CHECK_UNAVAILABLE") from None
    if proc.returncode:
        err = proc.stderr.lower()
        denied = any(word in err for word in (b"authentication failed", b"could not read username",
                     b"permission denied", b"access denied", b"403", b"terminal prompts disabled"))
        raise DispatchUnavailable("AUTH_OR_ACCESS_DENIED" if denied else "PUSH_CHECK_FAILED")
    # Accept only the exact proposed new refs. Never infer write access from ls-remote.
    changes = [line.split("\t")[:2] for line in proc.stdout.decode("utf-8", "replace").splitlines()
               if "\t" in line]
    if sorted(changes) != sorted([["*", f"{head}:{ref}"] for ref in refs]):
        raise DispatchUnavailable("UNVERIFIED_PUSH_PLAN")


def _validate_job_id(job_id: str) -> str:
    jid = (job_id or "").strip()
    if not JOB_ID_RE.fullmatch(jid):
        raise ValueError(f"invalid job_id {job_id!r}: must match ^[A-Za-z0-9_-]+$")
    return jid


def _validate_rel_posix_path(raw_path: str, label: str) -> str:
    s = (raw_path or "").strip()
    if not s or "\\" in s or s.startswith("/"):
        raise ValueError(f"unsafe {label} {raw_path!r}: expected relative POSIX path without backslashes")
    p = PurePosixPath(s)
    parts = p.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe {label} {raw_path!r}: '.' or '..' segments are forbidden")
    norm = p.as_posix()
    if norm in ("status.json", "CANCEL", "job.json"):
        raise ValueError(f"{label} {raw_path!r} collides with reserved protocol filename")
    return norm


def _require_explore_mode(action: str) -> None:
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        raise PermissionError(f"colab_remote {action} requires AUTO_RESEARCH_MODE=explore")


# Codex `--sandbox workspace-write` (the GPT Watch probe/confirm sessions) keeps every `.git` read-only even inside
# writable roots, so `git fetch` failed writing FETCH_HEAD and no boden/Colab job left the office machine
# (PR #37 follow-up, 2026-12-17). When the repository's git dir is not writable, every bridge git command runs
# against a private bare git dir under the git-ignored `_scratch/` (writable in that sandbox) that borrows the
# repository's objects through `objects/info/alternates` and includes its config (remotes, credentials, autocrlf).
# The sandbox itself is not widened. Only the worktree checks (`status`, `HEAD`) still read the real repository.
# AR_GIT_BRIDGE=1 forces the private git dir, AR_GIT_BRIDGE=0 never uses it.
BRIDGE_GIT_DIR_REL = "_scratch/git_bridge.git"
_BRIDGE_ENV_CACHE: dict[str, dict[str, str]] = {}


def _clean_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                                           "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _plain_git(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
                          env=_clean_git_env())
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout.decode("utf-8", "replace").strip()


def _dir_writable(path: Path) -> bool:
    """One create attempt. Not tempfile.mkstemp: on Windows it retries every PermissionError while os.access(W_OK)
    (blind to deny ACLs) says the directory is writable, i.e. it would spin forever on a read-only .git."""
    probe = path / f".ar-write-probe-{os.getpid()}-{os.urandom(8).hex()}"
    try:
        fd = os.open(str(probe), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError:
        return False
    os.close(fd)
    try:
        os.unlink(probe)
    except OSError:
        pass
    return True


def _bridge_env(repo: Path) -> dict[str, str]:
    """Env that points git at the private bridge git dir, or {} when the repository's own git dir is writable."""
    key = str(Path(repo).resolve())
    if key in _BRIDGE_ENV_CACHE:
        return _BRIDGE_ENV_CACHE[key]
    mode = os.environ.get("AR_GIT_BRIDGE", "").strip()
    env: dict[str, str] = {}
    if mode != "0":
        git_dir = Path(_plain_git(repo, ["rev-parse", "--absolute-git-dir"]))
        common = Path(_plain_git(repo, ["rev-parse", "--path-format=absolute", "--git-common-dir"]))
        if mode == "1" or not all(_dir_writable(d) for d in {git_dir, common, common / "objects"}):
            top = Path(_plain_git(repo, ["rev-parse", "--show-toplevel"]))
            env = {"GIT_DIR": str(_ensure_bridge_dir(top, common)), "GIT_WORK_TREE": str(top)}
    _BRIDGE_ENV_CACHE[key] = env
    return env


def _ensure_bridge_dir(top: Path, common: Path) -> Path:
    """Create (once, race-safe) the bare bridge git dir and refresh its alternates, config include and exclude
    (once per process: _bridge_env caches). Repository hooks and sparse-checkout do not apply to the bridge.
    Objects already present in the real repository are not copied: should its gc drop an unreachable one a bridge
    ref points to, git reports a bad object; delete _scratch/git_bridge.git and the next call rebuilds it from the
    remote."""
    bridge = top / BRIDGE_GIT_DIR_REL
    if not (bridge / "HEAD").is_file():
        bridge.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="git_bridge.tmp-", dir=str(bridge.parent)))
        subprocess.run(["git", "init", "-q", "--bare", str(tmp)], check=True, capture_output=True, timeout=60,
                       stdin=subprocess.DEVNULL, env=_clean_git_env())
        try:
            for attempt in range(4):
                try:
                    os.replace(tmp, bridge)
                    break
                except OSError:
                    if (bridge / "HEAD").is_file():  # another process created it first
                        break
                    if attempt == 3:
                        raise
                    time.sleep(0.2)  # Windows: a scanner may still hold the fresh directory
        finally:
            if tmp.exists():
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
    alt = bridge / "objects" / "info" / "alternates"
    want_alt = (common / "objects").resolve().as_posix() + "\n"
    if not alt.is_file() or alt.read_text(encoding="utf-8") != want_alt:
        _atomic_write_bytes(alt, want_alt.encode("utf-8"))
    cfg = bridge / "config"
    include = (common / "config").resolve().as_posix()
    cur = cfg.read_text(encoding="utf-8") if cfg.is_file() else ""
    if include not in cur:
        # The repository's config comes first and the bridge's own bare settings after it, so they win.
        _atomic_write_bytes(cfg, (f"[include]\n\tpath = {include}\n" + cur.replace("\tbare = true", "\tbare = false")
                                  ).encode("utf-8"))
    exclude = common / "info" / "exclude"
    if exclude.is_file():
        dest = bridge / "info" / "exclude"
        data = exclude.read_bytes()
        if not dest.is_file() or dest.read_bytes() != data:
            _atomic_write_bytes(dest, data)
    return bridge


def _git(
    repo: Path,
    args: list[str],
    *,
    remote_op: bool = False,
    input_bytes: bytes | None = None,
    extra_env: dict[str, str] | None = None,
    timeout: int = 120,
    check: bool = True,
    worktree_check: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    cmd = ["git"]
    if remote_op:
        cmd.extend(["-c", "http.sslBackend=openssl"])
    cmd.extend(args)
    bridge = {} if worktree_check else _bridge_env(repo)
    env = _clean_git_env() if bridge else os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.update(bridge)
    if extra_env:
        env.update(extra_env)
    if remote_op:
        env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    proc = subprocess.run(
        cmd,
        cwd=str(repo),
        input=input_bytes,
        stdin=subprocess.DEVNULL if input_bytes is None else None,
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    if check and proc.returncode != 0:
        if remote_op and args[0] == "push":
            raise RuntimeError(f"git push unconfirmed (exit {proc.returncode}); reconcile remote refs before retrying")
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        detail = stderr or stdout or f"rc={proc.returncode}"
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {detail}")
    return proc


def _run_preflight_strict(repo_root: Path, exp_dir: Path, stage: str) -> None:
    from scripts import audit_preflight as ap

    orig_root = ap.ROOT
    try:
        ap.ROOT = repo_root
        rep = ap.audit_dir(exp_dir, strict=True)
    finally:
        ap.ROOT = orig_root
    if stage == "probe" and not (exp_dir / "audit_manifest.json").exists():
        rep.errors = [
            e for e in rep.errors
            if not (e.startswith("[G24] ") and " has no audit_manifest.json (" in e)
        ]
    failures = rep.errors + [
        w for w in rep.warns if w.startswith(("[G5]", "[G6]", "[G8]", "[G14]", "[G34]"))
    ]
    if failures:
        raise RuntimeError("PREFLIGHT_BLOCKED: " + "; ".join(failures[:3]))


def _resolve_experiment_rel(repo_root: Path, raw_dir: str) -> tuple[Path, str]:
    cand = Path(raw_dir)
    exp_abs = (cand if cand.is_absolute() else (repo_root / cand)).resolve()
    if not exp_abs.is_dir():
        raise ValueError(f"missing experiment_dir: {exp_abs}")
    if not exp_abs.is_relative_to(repo_root) or exp_abs == repo_root:
        raise ValueError(f"experiment_dir {exp_abs} must be a subdirectory inside {repo_root}")
    return exp_abs, exp_abs.relative_to(repo_root).as_posix()


def _verify_clean_and_pushed(repo: Path, remote: str, requested_sha: str, job_id: str) -> str:
    status_out = _git(repo, ["status", "--porcelain", "--untracked-files=normal"],
                      worktree_check=True).stdout.decode("utf-8", "replace").strip()
    if status_out:
        first_line = status_out.splitlines()[0]
        raise ValueError(f"worktree is not clean (commit and push before submit): {first_line}")

    head_sha = _git(repo, ["rev-parse", "--verify", "HEAD^{commit}"],
                    worktree_check=True).stdout.decode("utf-8").strip().lower()
    if not SHA40_RE.fullmatch(head_sha):
        raise ValueError(f"failed to resolve 40-char HEAD SHA: {head_sha!r}")

    if requested_sha and requested_sha.upper() != "HEAD":
        req = requested_sha.strip().lower()
        if not SHA40_RE.fullmatch(req):
            raise ValueError(f"source_sha must be a 40-char lowercase hex SHA (got {requested_sha!r})")
        if req != head_sha:
            raise ValueError(
                f"source_sha {req} does not match checked-out clean HEAD {head_sha}; "
                "check out source_sha cleanly so local preflight audits the exact dispatched tree"
            )
    source_sha = head_sha

    ls_out = _git(repo, ["ls-remote", "--heads", remote], remote_op=True).stdout.decode("utf-8", "replace")
    job_ref = f"refs/heads/colab-jobs/{job_id}"
    res_ref = f"refs/heads/colab-results/{job_id}"
    normal_remote_tips: list[str] = []
    for line in ls_out.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        sha, ref = parts[0].lower(), parts[1]
        if ref == job_ref:
            raise FileExistsError(f"duplicate job_id: {job_ref} already exists on remote {remote} ({sha})")
        if ref == res_ref:
            raise FileExistsError(f"duplicate job_id: {res_ref} already exists on remote {remote} ({sha})")
        if not ref.startswith(("refs/heads/colab-jobs/", "refs/heads/colab-results/")):
            normal_remote_tips.append(sha)

    def _is_pushed_among(tips: list[str]) -> bool:
        for tip in tips:
            if tip == source_sha:
                return True
            chk = _git(repo, ["cat-file", "-e", f"{tip}^{{commit}}"], check=False)
            if chk.returncode == 0:
                anc = _git(repo, ["merge-base", "--is-ancestor", source_sha, tip], check=False)
                if anc.returncode == 0:
                    return True
        return False

    if not _is_pushed_among(normal_remote_tips):
        if normal_remote_tips:
            _git(repo, ["fetch", remote], remote_op=True, check=False)
        if not _is_pushed_among(normal_remote_tips):
            raise ValueError(f"source_sha {source_sha} has not been pushed to any branch on remote {remote}")

    return source_sha


MAX_SNAPSHOT_FILE_BYTES = 20 * 1024 * 1024
MAX_SNAPSHOT_TOTAL_BYTES = 50 * 1024 * 1024
# Never shipped even when not git-ignored (pathspec globs under the experiment directory).
_SNAPSHOT_EXCLUDE_GLOBS = (
    "**/__pycache__/**", "**/.pytest_cache/**", "**/.mypy_cache/**", "**/scratch/**",
    "**/*.pyc", "**/*.pyo", "**/*.pending", "**/*.pending.tmp", "**/*.dispatch", "**/*.lock", "**/*.log",
    "**/.result.*", "**/novelty_prefetched_*", "**/*.tmp.*", "**/.env", "**/.env.*",
)


def query_remote_status(
    repo: Path,
    remote: str = "origin",
    *,
    timeout: int = 15,
    inspect_in_flight: bool = False,
) -> dict[str, Any]:
    proc = _git(
        repo,
        ["ls-remote", "--heads", remote, "refs/heads/colab-jobs/*", "refs/heads/colab-results/*"],
        remote_op=True,
        timeout=timeout,
    )
    jobs: dict[str, str] = {}
    results: dict[str, str] = {}
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        sha, ref = parts[0].lower(), parts[1]
        if ref.startswith("refs/heads/colab-jobs/"):
            jobs[ref.removeprefix("refs/heads/colab-jobs/")] = sha
        elif ref.startswith("refs/heads/colab-results/"):
            results[ref.removeprefix("refs/heads/colab-results/")] = sha

    in_flight = sorted(jid for jid in jobs if jid not in results)
    ready = sorted(jid for jid in jobs if jid in results)
    orphan_results = sorted(jid for jid in results if jid not in jobs)
    in_flight_entries: list[dict[str, Any]] = [{"job_id": jid, "job_sha": jobs[jid]} for jid in in_flight]
    by_gpu: dict[str, int] = {}
    cancelled: list[str] = []

    if inspect_in_flight and in_flight:
        missing_specs: list[str] = []
        for jid in in_flight:
            jsha = jobs[jid]
            if _git(repo, ["cat-file", "-e", f"{jsha}^{{commit}}"], check=False).returncode != 0:
                missing_specs.append(f"+refs/heads/colab-jobs/{jid}:refs/colab_remote/jobs/{jid}")
        if missing_specs:
            _git(repo, ["fetch", "--no-tags", remote, *missing_specs], remote_op=True, timeout=timeout, check=False)

        active_entries: list[dict[str, Any]] = []
        for entry in in_flight_entries:
            jid, jsha = entry["job_id"], entry["job_sha"]
            if _git(repo, ["cat-file", "-e", f"{jsha}:colab_bridge/jobs/{jid}/CANCEL"], check=False).returncode == 0:
                cancelled.append(jid)  # the executor skips it before start; a started run is capped there
                continue
            req_gpu = "unknown"
            show_p = _git(repo, ["show", f"{jsha}:colab_bridge/jobs/{jid}/job.json"], check=False)
            if show_p.returncode == 0:
                try:
                    jobj = json.loads(show_p.stdout.decode("utf-8", "replace"))
                    req_gpu = str(jobj.get("gpu") or "unknown").strip() or "unknown"
                except ValueError:
                    req_gpu = "unknown"
            entry = dict(entry, requested_gpu=req_gpu)
            active_entries.append(entry)
            by_gpu[req_gpu] = by_gpu.get(req_gpu, 0) + 1
        in_flight_entries = active_entries

    out: dict[str, Any] = {
        "remote": remote,
        "in_flight_count": len(in_flight_entries),
        "ready_count": len(ready),
        "in_flight": in_flight_entries,
        "ready": [{"job_id": jid, "job_sha": jobs[jid], "result_sha": results[jid]} for jid in ready],
        "orphan_results": orphan_results,
    }
    if inspect_in_flight:
        # An unreadable spec may be a boden job: count it against both pools, never as free capacity.
        boden_cnt = by_gpu.get("boden-4090d", 0)
        out["in_flight_by_gpu"] = by_gpu
        out["cancelled"] = cancelled
        out["boden_in_flight_count"] = boden_cnt + by_gpu.get("unknown", 0)
        out["colab_in_flight_count"] = len(in_flight_entries) - boden_cnt
    return out


def _index_env(td: str) -> dict[str, str]:
    return {
        "GIT_INDEX_FILE": str(Path(td) / "index"),
        "GIT_AUTHOR_NAME": os.environ.get("COLAB_REMOTE_AUTHOR_NAME", DEFAULT_AUTHOR_NAME),
        "GIT_AUTHOR_EMAIL": os.environ.get("COLAB_REMOTE_AUTHOR_EMAIL", DEFAULT_AUTHOR_EMAIL),
        "GIT_COMMITTER_NAME": os.environ.get("COLAB_REMOTE_AUTHOR_NAME", DEFAULT_AUTHOR_NAME),
        "GIT_COMMITTER_EMAIL": os.environ.get("COLAB_REMOTE_AUTHOR_EMAIL", DEFAULT_AUTHOR_EMAIL),
    }


def _stage_tree(repo: Path, base_sha: str, exp_rel: str, extra_rels: list[str], idx_env: dict[str, str]) -> str:
    """On a temporary index over base_sha, stage what `git add` would commit for exp_rel: .gitignore and
    .gitattributes apply, CRLF becomes LF, deleted files are removed, symlinks stay links (their target is
    not read). Explicit extras are added even when ignored. The shared worktree index is never touched."""
    if any(ch in exp_rel for ch in "*?[]\\"):
        raise ValueError(f"experiment_dir {exp_rel!r} contains glob characters")
    _git(repo, ["read-tree", base_sha], extra_env=idx_env)
    excludes = [f":(exclude,glob){exp_rel}/{g}" for g in _SNAPSHOT_EXCLUDE_GLOBS]
    _git(repo, ["-c", "core.autocrlf=input", "add", "--all", "--", exp_rel, *excludes], extra_env=idx_env)
    if extra_rels:
        _git(repo, ["-c", "core.autocrlf=input", "add", "--force", "--", *extra_rels], extra_env=idx_env)
    return _git(repo, ["write-tree"], extra_env=idx_env).stdout.decode("utf-8").strip()


def _check_snapshot_size(repo: Path, base_sha: str, tree: str) -> None:
    """Size caps apply to the blobs this snapshot adds on top of the base (what the push uploads)."""
    raw = _git(repo, ["diff-tree", "-r", "-z", "--no-commit-id", "--no-renames", base_sha, tree]).stdout
    fields = raw.split(b"\0")
    new_blobs: list[tuple[str, str]] = []
    for meta, path in zip(fields[0::2], fields[1::2]):
        parts = meta.decode("ascii", "replace").split()
        if len(parts) == 5 and parts[4] in ("A", "M", "T") and parts[1] != "160000":
            new_blobs.append((parts[3], path.decode("utf-8", "replace")))
    if not new_blobs:
        return
    sizes = _git(repo, ["cat-file", "--batch-check=%(objectsize)"],
                 input_bytes="".join(f"{sha}\n" for sha, _ in new_blobs).encode()).stdout.decode().split()
    total = 0
    for (_, path), size in zip(new_blobs, sizes):
        n = int(size)
        if n > MAX_SNAPSHOT_FILE_BYTES:
            raise ValueError(f"refusing to stage oversized file ({n} bytes > 20 MiB) into git branch: {path}")
        total += n
    if total > MAX_SNAPSHOT_TOTAL_BYTES:
        raise ValueError(f"refusing to stage snapshot exceeding 50 MiB total cap ({total} bytes)")


def snapshot_drift(repo: Path, source_sha: str, exp_rel: str, extra_rels: list[str] | None = None) -> list[str]:
    """Paths under exp_rel, and explicit extra uploads, whose local content differs from the dispatched snapshot
    source_sha. results/ is the harvest destination (output, not input) and is ignored."""
    repo = repo.resolve()
    extras = list(extra_rels or [])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tree = _stage_tree(repo, source_sha, exp_rel, extras, _index_env(td))
    out = _git(repo, ["diff-tree", "-r", "-z", "--name-only", "--no-commit-id", source_sha, tree, "--",
                      exp_rel, *extras]).stdout.decode("utf-8", "replace")
    return [p for p in out.split("\0") if p and (p in extras or not p.startswith(f"{exp_rel}/results/"))]


def stage_experiment_snapshot(
    repo: Path,
    remote: str,
    exp_abs: Path,
    exp_rel: str,
    job_id: str,
    *,
    extra_files: list[Path] | None = None,
    push_if_needed: bool = True,
) -> str:
    """Build a clean 40-char source_sha from remote base + local experiment files without touching HEAD or index."""
    repo = repo.resolve()
    exp_abs = exp_abs.resolve()
    if exp_abs.relative_to(repo).as_posix() != exp_rel:
        raise ValueError(f"experiment_dir {exp_rel!r} does not match {exp_abs}")
    ls_out = _git(repo, ["ls-remote", "--heads", remote], remote_op=True).stdout.decode("utf-8", "replace")
    job_ref = f"refs/heads/colab-jobs/{job_id}"
    res_ref = f"refs/heads/colab-results/{job_id}"
    base_candidates: dict[str, str] = {}
    for line in ls_out.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        sha, ref = parts[0].lower(), parts[1]
        if ref == job_ref:
            raise FileExistsError(f"duplicate job_id: {job_ref} already exists on remote {remote} ({sha})")
        if ref == res_ref:
            raise FileExistsError(f"duplicate job_id: {res_ref} already exists on remote {remote} ({sha})")
        if not ref.startswith(("refs/heads/colab-jobs/", "refs/heads/colab-results/", "refs/heads/colab-src/")):
            base_candidates[ref] = sha

    if not base_candidates:
        raise ValueError(f"remote {remote} has no base branch to anchor experiment snapshot")

    base_ref = "refs/heads/main" if "refs/heads/main" in base_candidates else sorted(base_candidates)[0]
    base_sha = base_candidates[base_ref]
    if _git(repo, ["cat-file", "-e", f"{base_sha}^{{commit}}"], check=False).returncode != 0:
        branch_short = base_ref.removeprefix("refs/heads/")
        _git(repo, ["fetch", "--no-tags", remote, f"+{base_ref}:refs/colab_remote/base/{branch_short}"], remote_op=True)

    extra_rels: list[str] = []
    for ep in extra_files or []:
        ep_res = ep.resolve()
        if not ep_res.is_file() or not ep_res.is_relative_to(repo):
            raise ValueError(f"extra upload {ep} must be an existing file inside {repo}")
        extra_rels.append(ep_res.relative_to(repo).as_posix())

    base_tree = _git(repo, ["rev-parse", f"{base_sha}^{{tree}}"]).stdout.decode("utf-8").strip()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        idx_env = _index_env(td)
        staged_tree = _stage_tree(repo, base_sha, exp_rel, extra_rels, idx_env)
        if staged_tree == base_tree:
            return base_sha
        _check_snapshot_size(repo, base_sha, staged_tree)
        snap_sha = _git(
            repo,
            ["commit-tree", staged_tree, "-p", base_sha, "-m", f"chore(colab-src): stage {exp_rel} for {job_id}"],
            extra_env=idx_env,
        ).stdout.decode("utf-8").strip()

    if push_if_needed:
        _git(repo, ["push", remote, f"{snap_sha}:refs/heads/colab-src/{job_id}"], remote_op=True)
    return snap_sha


def _commit_single_added_file(
    repo: Path,
    *,
    parent_sha: str,
    rel_posix_path: str,
    content_bytes: bytes,
    message: str,
) -> str:
    existing = _git(repo, ["cat-file", "-e", f"{parent_sha}:{rel_posix_path}"], check=False)
    if existing.returncode == 0:
        raise FileExistsError(f"{rel_posix_path} already exists in parent commit {parent_sha}")

    blob_sha = _git(repo, ["hash-object", "-w", "--stdin"], input_bytes=content_bytes).stdout.decode("utf-8").strip()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        idx_env = {
            "GIT_INDEX_FILE": str(Path(td) / "index"),
            "GIT_AUTHOR_NAME": os.environ.get("COLAB_REMOTE_AUTHOR_NAME", DEFAULT_AUTHOR_NAME),
            "GIT_AUTHOR_EMAIL": os.environ.get("COLAB_REMOTE_AUTHOR_EMAIL", DEFAULT_AUTHOR_EMAIL),
            "GIT_COMMITTER_NAME": os.environ.get("COLAB_REMOTE_AUTHOR_NAME", DEFAULT_AUTHOR_NAME),
            "GIT_COMMITTER_EMAIL": os.environ.get("COLAB_REMOTE_AUTHOR_EMAIL", DEFAULT_AUTHOR_EMAIL),
        }
        _git(repo, ["read-tree", parent_sha], extra_env=idx_env)
        _git(
            repo,
            ["update-index", "--add", "--cacheinfo", f"100644,{blob_sha},{rel_posix_path}"],
            extra_env=idx_env,
        )
        tree_sha = _git(repo, ["write-tree"], extra_env=idx_env).stdout.decode("utf-8").strip()
        commit_sha = _git(
            repo,
            ["commit-tree", tree_sha, "-p", parent_sha, "-m", message],
            extra_env=idx_env,
        ).stdout.decode("utf-8").strip()

    diff_check = _git(
        repo,
        ["diff-tree", "--no-commit-id", "--name-status", "-r", parent_sha, commit_sha],
    ).stdout.decode("utf-8", "replace").strip()
    if diff_check != f"A\t{rel_posix_path}":
        raise RuntimeError(f"unexpected commit diff ({diff_check!r}); expected only A {rel_posix_path}")
    return commit_sha


def _build_job_payload(args: argparse.Namespace, job_id: str, source_sha: str, exp_rel: str) -> dict[str, Any]:
    gpu = (args.gpu or "").strip()
    if not gpu:
        raise ValueError("--gpu must be non-empty")

    fallbacks: list[str] = []
    for item in args.gpu_fallback or []:
        for tok in item.split(","):
            t = tok.strip()
            if t and t not in fallbacks:
                fallbacks.append(t)

    if args.timeout_min <= 0:
        raise ValueError("--timeout-min must be a positive integer")

    req_env: list[str] = []
    for name in args.required_env or []:
        n = name.strip()
        if not ENV_NAME_RE.fullmatch(n):
            raise ValueError(
                f"invalid --required-env {name!r}: only variable names matching ^[A-Za-z_][A-Za-z0-9_]*$ are allowed (never pass values/secrets)"
            )
        if n not in req_env:
            req_env.append(n)

    run_cmd = (args.run_cmd or "").strip()
    if not run_cmd:
        raise ValueError("--run-cmd must be non-empty")

    if args.done_criteria:
        dc = _parse_json_bytes(args.done_criteria.encode("utf-8"), "--done-criteria")
        if not isinstance(dc, dict):
            raise ValueError("--done-criteria must decode to a JSON object")
    else:
        dc = {
            "file": (args.done_file or "result.json").strip(),
            "require_keys": list(args.require_key or []),
        }

    done_file = dc.get("file")
    if done_file is not None:
        if not isinstance(done_file, str) or not done_file.strip():
            raise ValueError("done_criteria.file must be a non-empty relative path string")
        dc["file"] = _validate_rel_posix_path(done_file, "done_criteria.file")
    req_keys = dc.get("require_keys", [])
    if not isinstance(req_keys, list) or any(not isinstance(k, str) or not k for k in req_keys):
        raise ValueError("done_criteria.require_keys must be a list of non-empty strings")
    dc["require_keys"] = req_keys

    artifacts: list[str] = []
    for raw_art in args.artifact or []:
        norm_art = _validate_rel_posix_path(raw_art, "artifact")
        if norm_art not in artifacts:
            artifacts.append(norm_art)
    if dc.get("file") and dc["file"] not in artifacts:
        artifacts.append(dc["file"])
    if not artifacts:
        raise ValueError("at least one artifact (or done_criteria.file) is required")

    payload: dict[str, Any] = {
        "job_id": job_id,
        "source_sha": source_sha,
        "experiment_dir": exp_rel,
        "gpu": gpu,
        "gpu_fallback": fallbacks,
        "timeout_min": int(args.timeout_min),
        "required_env": req_env,
        "setup_cmd": args.setup_cmd or "",
        "smoke_cmd": args.smoke_cmd or "",
        "run_cmd": run_cmd,
        "artifacts": artifacts,
        "done_criteria": dc,
    }
    remote_env_name = (getattr(args, "env", "") or "").strip()
    if remote_env_name:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", remote_env_name):
            raise ValueError(f"invalid --env {remote_env_name!r}: expected ^[A-Za-z0-9_.-]+$ (e.g. sim311)")
        payload["env"] = remote_env_name
    if getattr(args, "share_ok", False):  # executor may pack this job with others on one GPU; absent = exclusive
        payload["share_ok"] = True
    return payload


def cmd_submit(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    _require_explore_mode("submit")
    job_id = _validate_job_id(args.job_id)
    exp_abs, exp_rel = _resolve_experiment_rel(repo, args.dir)

    # Validate payload structure early before git/network work (with placeholder sha if dry checking syntax)
    _run_preflight_strict(repo, exp_abs, args.stage)
    if getattr(args, "stage_exp", False):
        if not args.dry_run:
            preflight_dispatch(repo, args.remote, job_id, stage_source=True)
        source_sha = stage_experiment_snapshot(
            repo, args.remote, exp_abs, exp_rel, job_id, push_if_needed=not args.dry_run
        )
    else:
        source_sha = _verify_clean_and_pushed(repo, args.remote, args.source_sha, job_id)
        if not args.dry_run:
            preflight_dispatch(repo, args.remote, job_id, stage_source=False)
    payload = _build_job_payload(args, job_id, source_sha, exp_rel)
    job_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    if args.dry_run:
        print(job_bytes.decode("utf-8"), end="")
        return 0

    job_rel_path = f"colab_bridge/jobs/{job_id}/job.json"
    commit_sha = _commit_single_added_file(
        repo,
        parent_sha=source_sha,
        rel_posix_path=job_rel_path,
        content_bytes=job_bytes,
        message=f"chore(colab-job): dispatch {job_id}",
    )
    _git(
        repo,
        ["push", args.remote, f"{commit_sha}:refs/heads/colab-jobs/{job_id}"],
        remote_op=True,
    )
    print(
        f"COLAB_REMOTE_SUBMITTED job_id={job_id} source_sha={source_sha} "
        f"job_sha={commit_sha} branch=colab-jobs/{job_id}"
    )
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    _require_explore_mode("cancel")
    job_id = _validate_job_id(args.job_id)
    local_ref = f"refs/colab_remote/jobs/{job_id}"
    fetch_proc = _git(
        repo,
        ["fetch", "--no-tags", args.remote, f"+refs/heads/colab-jobs/{job_id}:{local_ref}"],
        remote_op=True,
        check=False,
    )
    if fetch_proc.returncode != 0:
        raise RuntimeError(f"dispatch branch colab-jobs/{job_id} not found on remote {args.remote}")
    tip_sha = _git(repo, ["rev-parse", "--verify", f"{local_ref}^{{commit}}"]).stdout.decode("utf-8").strip()

    job_rel = f"colab_bridge/jobs/{job_id}/job.json"
    if _git(repo, ["cat-file", "-e", f"{tip_sha}:{job_rel}"], check=False).returncode != 0:
        raise RuntimeError(f"colab-jobs/{job_id} ({tip_sha}) is missing {job_rel}")

    cancel_rel = f"colab_bridge/jobs/{job_id}/CANCEL"
    if _git(repo, ["cat-file", "-e", f"{tip_sha}:{cancel_rel}"], check=False).returncode == 0:
        print(f"COLAB_REMOTE_ALREADY_CANCELLED job_id={job_id} tip_sha={tip_sha}")
        return 0

    cancel_obj = {
        "job_id": job_id,
        "cancelled_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reason": (args.reason or "cancelled by local dispatcher").strip(),
    }
    cancel_bytes = (json.dumps(cancel_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    cancel_sha = _commit_single_added_file(
        repo,
        parent_sha=tip_sha,
        rel_posix_path=cancel_rel,
        content_bytes=cancel_bytes,
        message=f"chore(colab-job): cancel {job_id}",
    )
    _git(
        repo,
        ["push", args.remote, f"{cancel_sha}:refs/heads/colab-jobs/{job_id}"],
        remote_op=True,
    )
    print(f"COLAB_REMOTE_CANCELLED job_id={job_id} cancel_sha={cancel_sha} branch=colab-jobs/{job_id}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    summary = query_remote_status(repo, args.remote, timeout=30, inspect_in_flight=True)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        in_ids = [x["job_id"] for x in summary["in_flight"]]
        rd_ids = [x["job_id"] for x in summary["ready"]]
        in_str = ",".join(in_ids) if in_ids else "-"
        rd_str = ",".join(rd_ids[-5:]) if rd_ids else "-"
        print(
            f"COLAB_REMOTE_STATUS in_flight={summary['in_flight_count']} ready={summary['ready_count']} "
            f"boden={summary['boden_in_flight_count']} colab={summary['colab_in_flight_count']} "
            f"cancelled={len(summary['cancelled'])} active_jobs=[{in_str}] recent_ready=[{rd_str}]"
        )
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    job_id = _validate_job_id(args.job_id)
    if args.timeout_sec <= 0 or args.poll_sec <= 0:
        raise ValueError("--timeout-sec and --poll-sec must be positive")

    target_ref = f"refs/heads/colab-results/{job_id}"
    deadline = time.monotonic() + float(args.timeout_sec)
    while True:
        proc = _git(repo, ["ls-remote", args.remote, target_ref], remote_op=True, check=False, timeout=30)
        if proc.returncode == 0:
            out = proc.stdout.decode("utf-8", "replace").strip()
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == target_ref and SHA40_RE.fullmatch(parts[0].lower()):
                    print(f"COLAB_REMOTE_READY job_id={job_id} result_sha={parts[0].lower()}")
                    return 0
        else:
            err = proc.stderr.decode("utf-8", "replace").strip()
            print(f"COLAB_REMOTE_WAIT_WARN job_id={job_id} ls-remote rc={proc.returncode}: {err[:160]}", file=sys.stderr)

        now = time.monotonic()
        if now >= deadline:
            print(f"COLAB_REMOTE_TIMEOUT job_id={job_id} timeout_sec={args.timeout_sec}", file=sys.stderr)
            return 3
        time.sleep(min(float(args.poll_sec), max(0.0, deadline - now)))


def _verify_result_commit_boundary(repo: Path, result_sha: str, job_id: str) -> list[str]:
    allowed_prefix = f"colab_bridge/results/{job_id}/"
    parents_raw = _git(repo, ["rev-list", "--parents", "-n", "1", result_sha]).stdout.decode("utf-8").strip().split()
    parents = parents_raw[1:]
    if not parents:
        all_files = _git(repo, ["ls-tree", "-r", "--name-only", result_sha]).stdout.decode("utf-8", "replace").splitlines()
        outside = [f for f in all_files if f and not f.startswith(allowed_prefix)]
    else:
        outside = []
        for p_sha in parents:
            changed = _git(
                repo,
                ["diff-tree", "--no-commit-id", "--name-only", "-r", p_sha, result_sha],
            ).stdout.decode("utf-8", "replace").splitlines()
            outside.extend(f for f in changed if f and not f.startswith(allowed_prefix))
    if outside:
        raise ValueError(
            f"result branch colab-results/{job_id} modified files outside {allowed_prefix}: {outside[:3]}"
        )
    scoped_files = [
        f for f in _git(
            repo,
            ["ls-tree", "-r", "--name-only", result_sha, "--", allowed_prefix],
        ).stdout.decode("utf-8", "replace").splitlines()
        if f
    ]
    if not scoped_files:
        raise ValueError(f"result branch colab-results/{job_id} contains no files under {allowed_prefix}")
    return scoped_files


def _read_git_blob(repo: Path, rev: str, rel_posix: str) -> bytes:
    typ = _git(repo, ["cat-file", "-t", f"{rev}:{rel_posix}"], check=False)
    if typ.returncode != 0 or typ.stdout.decode("utf-8", "replace").strip() != "blob":
        raise FileNotFoundError(f"missing blob in {rev[:12]}: {rel_posix}")
    return _git(repo, ["cat-file", "blob", f"{rev}:{rel_posix}"]).stdout


# nvidia-smi names of the tiers the executor serves (Colab G4 = RTX PRO 6000 Blackwell). A card must be named by an
# allowed tier; a new tier needs its name here first.
_GPU_NAME_RE = {"boden-4090d": r"4090\s*D\b", "T4": r"\bT4\b", "L4": r"\bL4\b", "A100": r"\bA100\b",
                "G4": r"RTX\s*PRO\s*6000"}


def _check_actual_gpu(job_obj: dict[str, Any], status_obj: dict[str, Any]) -> None:
    """A completed receipt must say which card ran it, and that card must be the requested tier or, when the
    executor fell back, one of the dispatched fallbacks (G12 and the boden quota rest on this)."""
    req = str(job_obj.get("gpu") or "")
    fallbacks = [str(x) for x in job_obj.get("gpu_fallback") or []]
    actual = str(status_obj.get("actual_gpu") or "").strip()
    used_fb = status_obj.get("fallback_used")
    if status_obj.get("requested_gpu") != req or type(used_fb) is not bool or not actual:
        raise ValueError("status.json must echo requested_gpu and report actual_gpu and boolean fallback_used")
    tiers = fallbacks if used_fb else [req]
    if not tiers:
        raise ValueError(f"job requested {req} without fallback but status reports fallback_used")
    named = {t for t, rx in _GPU_NAME_RE.items() if re.search(rx, actual, re.I)}
    if not named & set(tiers):
        raise ValueError(f"actual_gpu {actual!r} is not an allowed tier {tiers}")


def collect_job(
    repo: Path,
    remote: str,
    job_id: str,
    *,
    dir_override: str = "",
    expected_source_sha: str = "",
    dest_overrides: dict[str, Path] | None = None,
) -> dict[str, Any]:
    repo = repo.resolve()
    job_id = _validate_job_id(job_id)

    job_ref_local = f"refs/colab_remote/jobs/{job_id}"
    res_ref_local = f"refs/colab_remote/results/{job_id}"
    f_job = _git(
        repo,
        ["fetch", "--no-tags", remote, f"+refs/heads/colab-jobs/{job_id}:{job_ref_local}"],
        remote_op=True,
        check=False,
    )
    if f_job.returncode != 0:
        raise RuntimeError(f"dispatch branch colab-jobs/{job_id} not found on remote {remote}")
    f_res = _git(
        repo,
        ["fetch", "--no-tags", remote, f"+refs/heads/colab-results/{job_id}:{res_ref_local}"],
        remote_op=True,
        check=False,
    )
    if f_res.returncode != 0:
        raise RuntimeError(f"result branch colab-results/{job_id} not found on remote {remote}")

    job_tip = _git(repo, ["rev-parse", "--verify", f"{job_ref_local}^{{commit}}"]).stdout.decode("utf-8").strip()
    res_tip = _git(repo, ["rev-parse", "--verify", f"{res_ref_local}^{{commit}}"]).stdout.decode("utf-8").strip()

    cancel_rel = f"colab_bridge/jobs/{job_id}/CANCEL"
    if _git(repo, ["cat-file", "-e", f"{job_tip}:{cancel_rel}"], check=False).returncode == 0:
        raise RuntimeError(f"job {job_id} was cancelled ({cancel_rel} present on colab-jobs/{job_id})")

    job_raw = _read_git_blob(repo, job_tip, f"colab_bridge/jobs/{job_id}/job.json")
    job_obj = _parse_json_bytes(job_raw, f"colab-jobs/{job_id}:job.json")
    if not isinstance(job_obj, dict) or job_obj.get("job_id") != job_id:
        raise ValueError(f"corrupt dispatch job.json on colab-jobs/{job_id}")
    expected_sha = str(job_obj.get("source_sha") or "").lower()
    if not SHA40_RE.fullmatch(expected_sha):
        raise ValueError(f"invalid source_sha in dispatch job.json: {expected_sha!r}")
    if expected_source_sha and expected_source_sha.strip().lower() != expected_sha:
        raise ValueError(
            f"--expected-source-sha {expected_source_sha} != dispatched source_sha {expected_sha}"
        )

    exp_abs, exp_rel = _resolve_experiment_rel(repo, dir_override or str(job_obj.get("experiment_dir") or ""))
    if exp_rel != job_obj.get("experiment_dir"):
        raise ValueError(
            f"experiment_dir mismatch: requested {exp_rel!r} != dispatched {job_obj.get('experiment_dir')!r}"
        )

    scoped_files = _verify_result_commit_boundary(repo, res_tip, job_id)
    res_prefix = f"colab_bridge/results/{job_id}/"
    status_raw = _read_git_blob(repo, res_tip, f"{res_prefix}status.json")
    status_obj = _parse_json_bytes(status_raw, f"colab-results/{job_id}:status.json")
    if not isinstance(status_obj, dict):
        raise ValueError("status.json must be a JSON object")

    got_jid = status_obj.get("job_id")
    if got_jid != job_id:
        raise ValueError(f"status.json job_id mismatch: expected {job_id!r}, got {got_jid!r}")

    got_sha = str(status_obj.get("source_sha") or "").lower()
    if got_sha != expected_sha:
        raise ValueError(f"status.json source_sha mismatch: dispatched {expected_sha}, got {got_sha!r}")

    got_status = str(status_obj.get("status") or "")
    if got_status != "completed":
        reason = status_obj.get("reason") or status_obj.get("error") or status_obj.get("message") or ""
        raise RuntimeError(f"remote job status is {got_status!r} (not 'completed') {reason}".strip())
    _check_actual_gpu(job_obj, status_obj)

    artifacts = [_validate_rel_posix_path(a, "artifact") for a in (job_obj.get("artifacts") or [])]
    dc = job_obj.get("done_criteria") or {}
    if not isinstance(dc, dict):
        raise ValueError("job.json done_criteria must be a JSON object")
    done_file = dc.get("file")
    req_keys = dc.get("require_keys") or []
    if done_file is not None:
        done_file = _validate_rel_posix_path(str(done_file), "done_criteria.file")
        if done_file not in artifacts:
            artifacts.append(done_file)
    if not artifacts:
        raise ValueError("no artifacts declared in job.json")

    staged_artifacts: dict[str, bytes] = {}
    for rel in artifacts:
        raw = _read_git_blob(repo, res_tip, f"{res_prefix}{rel}")
        if rel.lower().endswith(".json"):
            parsed = _parse_json_bytes(raw, f"artifact:{rel}")
            if not isinstance(parsed, (dict, list)) or not parsed:
                raise ValueError(f"artifact {rel} is an empty or scalar JSON payload")
        staged_artifacts[rel] = raw

    if done_file is not None:
        done_payload = _parse_json_bytes(staged_artifacts[done_file], f"done_criteria:{done_file}")
        if not isinstance(done_payload, (dict, list)) or not done_payload:
            raise ValueError(f"done_criteria file {done_file} is empty or invalid")
        for req_k in req_keys:
            if not isinstance(done_payload, dict) or done_payload.get(req_k) is None:
                raise ValueError(f"done_criteria file {done_file} missing required key: {req_k!r}")

    staged_logs: dict[str, bytes] = {}
    for full_rel in scoped_files:
        sub = full_rel[len(res_prefix):]
        if sub == "status.json" or sub in staged_artifacts:
            continue
        if "/" not in sub and sub.endswith((".log", ".txt")):
            staged_logs[sub] = _read_git_blob(repo, res_tip, full_rel)

    results_dir = exp_abs / "results"
    receipt_dir = results_dir / "colab_remote" / job_id
    written_paths: dict[str, Path] = {}
    overrides = dest_overrides or {}
    for rel, raw in staged_artifacts.items():
        dst = overrides.get(rel) or (results_dir / Path(*PurePosixPath(rel).parts))
        _atomic_write_bytes(dst, raw)
        written_paths[rel] = dst
    _atomic_write_bytes(receipt_dir / "status.json", status_raw)
    for log_name, log_raw in staged_logs.items():
        _atomic_write_bytes(receipt_dir / log_name, log_raw)

    return {
        "job_id": job_id,
        "source_sha": expected_sha,
        "result_sha": res_tip,
        "status_receipt": receipt_dir / "status.json",
        "written_paths": written_paths,
        "artifacts_bytes": staged_artifacts,
        "status": status_obj,
    }


def cmd_collect(args: argparse.Namespace) -> int:
    info = collect_job(
        args.repo.resolve(),
        args.remote,
        args.job_id,
        dir_override=args.dir,
        expected_source_sha=args.expected_source_sha,
    )
    print(
        f"COLAB_REMOTE_COLLECTED job_id={info['job_id']} source_sha={info['source_sha']} "
        f"result_sha={info['result_sha']} status_receipt={info['status_receipt']} "
        f"artifacts={','.join(info['written_paths'])}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Git-branch remote Colab (g1) dispatcher, zero-LLM waiter, canceller, and verified harvester"
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--job-id", required=True, help="Job ID matching ^[A-Za-z0-9_-]+$, e.g. <ID>_<stage>_<yyyymmddHHMM>")
        sp.add_argument("--remote", default="origin", help="Git remote name or URL/path (default: origin)")
        sp.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Local git repository root")

    ps = sub.add_parser("submit", help="Run preflight, verify clean pushed source_sha, and push colab-jobs/<job_id>")
    _add_common(ps)
    ps.add_argument("--dir", required=True, help="Experiment directory (e.g. experiments/<slug>)")
    ps.add_argument("--stage", choices=("probe", "confirm"), default="confirm", help="Preflight stage (use 'probe' for first probe)")
    ps.add_argument("--source-sha", default="HEAD", help="40-char pushed source commit SHA (default: HEAD)")
    ps.add_argument("--gpu", default="L4", help="Requested primary GPU tier (default: L4)")
    ps.add_argument("--gpu-fallback", action="append", default=[], help="Fallback GPU tier(s), repeatable or comma-separated")
    ps.add_argument("--timeout-min", type=int, default=60, help="Remote wall-clock timeout in minutes (default: 60)")
    ps.add_argument("--required-env", action="append", default=[], help="Required env var NAME only (repeatable; values forbidden)")
    ps.add_argument("--env", default="", help="Optional pre-provisioned remote venv name (e.g. 'sim311' on boden-4090d)")
    ps.add_argument("--share-ok", action="store_true",
                    help="Allow the executor to run this job on a GPU shared with other jobs (ordinary training only; "
                         "never for wall-clock/FPS/latency measurements). Default: exclusive GPU")
    ps.add_argument("--setup-cmd", default="", help="Optional environment setup shell command")
    ps.add_argument("--smoke-cmd", default="", help="Optional fast smoke shell command before main run")
    ps.add_argument("--run-cmd", required=True, help="Main shell command writing outputs under $OUT_DIR")
    ps.add_argument("--artifact", action="append", default=[], help="Relative output file under $OUT_DIR to harvest (repeatable)")
    ps.add_argument("--done-file", default="result.json", help="Primary JSON output filename under $OUT_DIR (default: result.json)")
    ps.add_argument("--require-key", action="append", default=[], help="Required non-null top-level key in --done-file (repeatable)")
    ps.add_argument("--done-criteria", default="", help="Full JSON override for done_criteria object")
    ps.add_argument("--stage-exp", action="store_true", help="Stage what git would commit for experiment_dir (ignore rules apply) onto colab-src/<job_id> (safe on shared dirty worktrees)")
    ps.add_argument("--dry-run", action="store_true", help="Run preflight and remote checks, print job.json without pushing")

    pw = sub.add_parser("wait", help="Zero-LLM poll git ls-remote every 60s until colab-results/<job_id> appears (timeout -> exit 3)")
    _add_common(pw)
    pw.add_argument("--timeout-sec", type=float, default=14400.0, help="Total wait timeout in seconds (default: 14400)")
    pw.add_argument("--poll-sec", type=float, default=60.0, help="git ls-remote polling interval in seconds (default: 60)")

    pc = sub.add_parser("collect", help="Fetch colab-results/<job_id>, verify status.json & done_criteria, copy artifacts to results/")
    _add_common(pc)
    pc.add_argument("--dir", default="", help="Optional experiment_dir cross-check against dispatched job.json")
    pc.add_argument("--expected-source-sha", default="", help="Optional 40-char source_sha cross-check")

    px = sub.add_parser("cancel", help="Append colab_bridge/jobs/<job_id>/CANCEL to colab-jobs/<job_id>")
    _add_common(px)
    px.add_argument("--reason", default="", help="Optional cancellation reason recorded in CANCEL")

    pst = sub.add_parser("status", help="Read-only zero-LLM queue check of remote colab-jobs/* and colab-results/*")
    pst.add_argument("--remote", default="origin", help="Git remote name or URL/path (default: origin)")
    pst.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT, help="Local git repository root")
    pst.add_argument("--json", action="store_true", help="Output structured JSON status")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcmd == "submit":
            return cmd_submit(args)
        if args.subcmd == "wait":
            return cmd_wait(args)
        if args.subcmd == "collect":
            return cmd_collect(args)
        if args.subcmd == "cancel":
            return cmd_cancel(args)
        if args.subcmd == "status":
            return cmd_status(args)
        parser.error(f"unknown subcommand {args.subcmd!r}")
        return 2
    except (PermissionError, ValueError, FileExistsError) as exc:
        print(f"COLAB_REMOTE_REJECTED subcmd={args.subcmd}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"COLAB_REMOTE_ERROR subcmd={args.subcmd}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
