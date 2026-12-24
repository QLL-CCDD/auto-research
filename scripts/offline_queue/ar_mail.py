#!/usr/bin/env python3
"""Shared mailbox between conversations of any runtime (Antigravity, Codex) and the still.fail side.

Local mail lives in the shared offline-queue, so every conversation on the office machine reads and writes the
same files whatever runtime it runs on:

    <Q>/mail/<address>/new/<id>.json     unread
    <Q>/mail/<address>/done/<id>.json    handled (ack)

Addresses are the fixed roles below or an active lane `name` of nv_lanes.json (Codex lanes are registered as
GPT-B, GPT-F, GPT-D01 ...; Antigravity windows under the name they enrolled). Unknown addresses are refused so a
message is never dropped into a box nobody reads. There is no broadcast.

The address `remote` is the still.fail main conversation. A message to it is also pushed as a single-file root
commit to `refs/heads/ar-mail/up/<id>`; the still.fail side answers on `refs/heads/ar-mail/down/<id>` and `sync`
delivers those into the named local box, then deletes the branch. The repository is public: never put secrets,
credentials or unpublished full manuscripts in a message; give a path instead.

Waiting is zero-token: `wait --to <address>` blocks until the box has unread mail (an Antigravity conversation
keeps it as a background task; it ends and wakes the conversation when mail arrives).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
if __package__:
    from . import wait_job_done as wq  # same module instance as `from scripts.offline_queue import wait_job_done`
else:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import wait_job_done as wq  # noqa: E402  (shared queue dir and lane registry)

ROLES = ("idea-manager", "monitor", "auditor", "controller", "upgrade", "remote", "gpt")  # gpt: Codex executor (docs/GPT_BRIDGE.md)
ADDR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
MANAGER_ID_FILE_RE = re.compile(r"^idea_manager_([A-Za-z0-9][A-Za-z0-9_-]{0,40})_id\.txt$")
LANE_TRACK_OWNER_RE = re.compile(r"^\[([A-Za-z0-9][A-Za-z0-9._-]{0,47})\]")
ID_RE = re.compile(r"^\d{8}T\d{6}Z-[a-z0-9]{8}$")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_SUBJECT, MAX_BODY, MAX_REFS, MAX_REF, MAX_BLOB = 120, 4000, 8, 300, 64 * 1024
UP, DOWN = "refs/heads/ar-mail/up/", "refs/heads/ar-mail/down/"
SYNC_MIN_INTERVAL_S = 300.0


class RegistryUnreadable(Exception):
    """nv_lanes.json could not be read right now: retry later, never treat it as 'no lanes'."""


def _qdir(qdir: Path | None = None) -> Path:
    return Path(qdir) if qdir is not None else wq.STATE_DIR


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)


def _read_text(path: Path, tries: int = 6) -> str:
    """Windows: a reader can meet another process's os.replace (PermissionError); retry briefly."""
    for n in range(tries):
        try:
            return path.read_text(encoding="utf-8-sig")
        except PermissionError:
            if n == tries - 1:
                raise
            time.sleep(0.05 * (n + 1))
    raise OSError("unreachable")


@contextmanager
def _try_lock(path: Path):
    """Non-blocking exclusive lock; yields False when another process holds it. Network git work runs under this
    lock, so a second caller skips instead of blocking (msvcrt LK_LOCK gives up after ~10 s on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fp:
        try:
            if os.name == "nt":
                import msvcrt
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if os.name == "nt":
                import msvcrt
                fp.seek(0)
                try:
                    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass


@contextmanager
def _box_lock(box: Path):
    """Short local lock (no network inside) serialising ack/delivery of one box."""
    box.mkdir(parents=True, exist_ok=True)
    for _ in range(200):
        with _try_lock(box / ".lock") as ok:
            if ok:
                yield
                return
        time.sleep(0.05)
    raise TimeoutError(f"mailbox {box.name} busy")


def manager_id_map(qdir: Path | None = None) -> dict[str, str]:
    """Discover registered sub-managers from existing `idea_manager_<tag>_id.txt` files (zero extra registry).

    Naming rule:
    - `idea_manager_im_<slug>_id.txt` -> `im-<slug>` (e.g. `im-iclr`, `im-jepa`, `im-a2rsim`)
    - other `idea_manager_<slug>_id.txt` -> `idea-manager-<slug>` (avoids role/lane collisions)
    Legacy `idea_manager_id.txt` stays mapped to built-in `idea-manager`.
    """
    base = _qdir(qdir)
    out: dict[str, str] = {}
    if not base.is_dir():
        return out
    try:
        candidates = sorted(base.glob("idea_manager_*_id.txt"))
    except OSError:
        return out
    for p in candidates:
        m = MANAGER_ID_FILE_RE.match(p.name)
        if not m or not p.is_file():
            continue
        try:
            cid = _read_text(p).strip()
        except OSError:
            continue
        if not cid:
            continue
        tag = m.group(1).lower().replace("_", "-")
        addr = tag if tag.startswith("im-") else f"idea-manager-{tag}"
        if ADDR_RE.match(addr) and addr not in ROLES:
            out[addr] = cid
    return out


def manager_names(qdir: Path | None = None) -> set[str]:
    return set(manager_id_map(qdir).keys())


def lane_owner(lane: dict, known_managers: set[str] | None = None) -> str:
    """Resolve owning manager for a lane record: explicit `owner` first, then legacy `[<manager>]` track prefix."""
    if not isinstance(lane, dict):
        return ""
    explicit = str(lane.get("owner") or lane.get("owner_manager") or "").strip()
    if explicit:
        if known_managers is None or explicit == "idea-manager" or explicit in known_managers:
            return explicit
        return ""
    track = str(lane.get("track") or "").strip()
    m = LANE_TRACK_OWNER_RE.match(track)
    if m:
        cand = m.group(1).strip()
        if known_managers is None or cand == "idea-manager" or cand in known_managers:
            return cand
    return ""


def lane_owners(qdir: Path | None = None) -> dict[str, str]:
    """Return {active_lane_name: owning_manager} from nv_lanes.json (supports explicit owner and legacy [tag] track)."""
    p = _qdir(qdir) / "nv_lanes.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(_read_text(p))
        rows = raw if isinstance(raw, list) else raw.get("lanes", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RegistryUnreadable(f"{p}: {type(exc).__name__}") from exc
    known = manager_names(qdir)
    out: dict[str, str] = {}
    for r in rows:
        if isinstance(r, dict) and r.get("active", True) and r.get("name"):
            owner = lane_owner(r, known_managers=known)
            if owner:
                out[str(r["name"])] = owner
    return out


def lane_legacy_owners(qdir: Path | None = None) -> dict[str, set[str]]:
    """Return {active_lane_name: {retired_owner, ...}} from optional `legacy_owners` in nv_lanes.json.

    Used ONLY for read-only verification of historical frozen `general_authorizations/<topic>.json`
    after consolidating 1-to-1 managers into a multi-lane manager; NEVER grants signing authority
    for new approvals.
    """
    p = _qdir(qdir) / "nv_lanes.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(_read_text(p))
        rows = raw if isinstance(raw, list) else raw.get("lanes", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RegistryUnreadable(f"{p}: {type(exc).__name__}") from exc
    out: dict[str, set[str]] = {}
    for r in rows:
        if isinstance(r, dict) and r.get("active", True) and r.get("name"):
            raw_leg = r.get("legacy_owners")
            if isinstance(raw_leg, list):
                cleaned = {str(x).strip() for x in raw_leg if isinstance(x, str) and str(x).strip()}
                if cleaned:
                    out[str(r["name"])] = cleaned
    return out


def lane_names(qdir: Path | None = None) -> set[str]:
    p = _qdir(qdir) / "nv_lanes.json"
    if not p.exists():
        return set()
    try:
        raw = json.loads(_read_text(p))
        rows = raw if isinstance(raw, list) else raw.get("lanes", [])
        return {str(r["name"]) for r in rows if isinstance(r, dict) and r.get("active", True) and r.get("name")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RegistryUnreadable(f"{p}: {type(exc).__name__}") from exc


def check_address(addr: str, qdir: Path | None = None) -> str:
    addr = (addr or "").strip()
    if addr in ROLES:
        return addr
    if ADDR_RE.match(addr) and (addr in manager_names(qdir) or addr in lane_names(qdir)):
        return addr
    raise ValueError(f"unknown mail address {addr!r}: use a role ({', '.join(ROLES)}), a registered idea manager "
                     "(idea_manager_*_id.txt), or an active lane name of nv_lanes.json (Codex lanes are GPT-B, GPT-F, GPT-Dxx)")


def _box(addr: str, qdir: Path | None = None) -> Path:
    if not ADDR_RE.match(addr):
        raise ValueError(f"bad address {addr!r}")
    return _qdir(qdir) / "mail" / addr


def _write_new(path: Path, msg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(msg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if n == 5:
                raise
            time.sleep(0.05 * (n + 1))


def _one_line(text: str, limit: int) -> str:
    return CTRL_RE.sub(" ", str(text)).strip()[:limit]


def make_message(sender: str, to: str, subject: str, body: str, refs: list[str] | None = None,
                 reply_to: str = "", origin: str = "local") -> dict:
    sender, subject, body = _one_line(sender, 200), " ".join(_one_line(subject, 400).split()), str(body).strip()
    if not sender or len(sender) > 64:
        raise ValueError("--from needs your role or lane name (<=64 chars)")
    if not subject or len(subject) > MAX_SUBJECT:
        raise ValueError(f"subject needs 1..{MAX_SUBJECT} chars: say the one thing this message is about")
    if len(body) > MAX_BODY:
        raise ValueError(f"body is {len(body)} chars (> {MAX_BODY}); write the material to a file and pass --ref")
    refs = [_one_line(r, 10 * MAX_REF) for r in (refs or []) if _one_line(r, 10 * MAX_REF)]
    if len(refs) > MAX_REFS or any(len(r) > MAX_REF for r in refs):
        raise ValueError(f"at most {MAX_REFS} --ref of <= {MAX_REF} chars each")
    if reply_to and not ID_RE.match(reply_to):
        raise ValueError("--reply-to takes a message id")
    return {"id": new_id(), "from": sender, "to": to, "subject": subject, "body": body, "refs": refs,
            "reply_to": reply_to, "sent_at": _now_iso(), "origin": origin}


def resolve_manager_recipient(sender: str, to: str, subject: str = "", body: str = "", qdir: Path | None = None) -> str:
    """When sending to legacy `idea-manager` under multi-manager mode, auto-route to the owning sub-manager.

    Priority:
      1) Explicit `[<manager>]` tag in subject matching a registered sub-manager;
      2) `sender` is an active lane whose owner is a registered sub-manager;
      3) Subject (or leading body) names exactly one active lane's owning sub-manager (e.g. controller cc `NV201-01`);
      4) Fallback to `idea-manager` (preserves legacy single-manager mode and untagged messages).
    """
    if to != "idea-manager":
        return to
    mgrs = manager_names(qdir)
    if not mgrs:
        return to
    subj = str(subject or "")
    for tag in re.findall(r"\[([A-Za-z0-9][A-Za-z0-9._-]{0,47})\]", subj):
        low = tag.strip().lower()
        if low in mgrs:
            return low
    try:
        owners = lane_owners(qdir)
    except RegistryUnreadable:
        owners = {}
    if sender in owners and owners[sender] in mgrs:
        return owners[sender]
    probe_text = subj + "\n" + str(body or "")[:300]
    matched_owners: set[str] = set()
    for lname, owner in owners.items():
        if owner not in mgrs:
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(lname)}(?:-[0-9]+)?(?![A-Za-z0-9_])", probe_text):
            matched_owners.add(owner)
    if len(matched_owners) == 1:
        return next(iter(matched_owners))
    return to


def send(sender: str, to: str, subject: str, body: str = "", refs: list[str] | None = None, reply_to: str = "",
         push: bool = True, qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    requested_to = check_address(to, qdir)
    actual_to = resolve_manager_recipient(sender, requested_to, subject, body, qdir)
    msg = make_message(sender, actual_to, subject, body, refs, reply_to)
    if actual_to != requested_to:
        msg["routed_from"] = requested_to
    _write_new(_box(actual_to, qdir) / "new" / f"{msg['id']}.json", msg)
    out = {"id": msg["id"], "to": actual_to, "pushed": False}
    if actual_to != requested_to:
        out["routed_from"] = requested_to
    if actual_to == "remote" and push:
        try:
            res = push_outbox(qdir=qdir, repo=repo, remote=remote)
            out["pushed"] = msg["id"] in res["pushed"]
            if not out["pushed"]:
                out["push_error"] = ("another sync is pushing; queued" if res.get("busy")
                                     else (res["errors"] or ["not pushed"])[0][:200]).replace(" ", "_")
        except Exception as exc:  # stays queued; patrol/sync retries
            out["push_error"] = f"{type(exc).__name__}:{str(exc)[:160]}".replace(" ", "_")
    return out


def _read_dir(d: Path) -> list[dict]:
    out = []
    try:
        files = sorted(d.glob("*.json")) if d.is_dir() else []
    except OSError:
        files = []
    for f in files:
        try:
            m = json.loads(_read_text(f))
        except FileNotFoundError:
            continue  # acked by another process meanwhile
        except (OSError, ValueError) as exc:
            out.append({"id": f.stem, "corrupt": type(exc).__name__})
            continue
        if isinstance(m, dict) and m.get("id") == f.stem:
            out.append(m)
        else:
            out.append({"id": f.stem, "corrupt": "id mismatch or not an object"})
    return out


def inbox(addr: str, include_done: bool = False, qdir: Path | None = None) -> list[dict]:
    box = _box(check_address(addr, qdir), qdir)
    rows = [dict(m, state="new") for m in _read_dir(box / "new")]
    if include_done:
        rows += [dict(m, state="done") for m in _read_dir(box / "done")]
    return rows


def _ack_box(box: Path, ids: list[str], note: str) -> list[str]:
    done = []
    with _box_lock(box):
        for mid in ids:
            if not ID_RE.match(mid):
                raise ValueError(f"bad message id {mid!r}")
            src, dst = box / "new" / f"{mid}.json", box / "done" / f"{mid}.json"
            if not src.is_file():
                if dst.is_file():
                    done.append(mid)  # already handled: idempotent
                    continue
                raise FileNotFoundError(f"{mid} is not in {box.name}'s inbox")
            try:
                msg = json.loads(_read_text(src))
            except ValueError:
                msg = None
            if not isinstance(msg, dict):
                msg = {"id": mid, "corrupt": True}
            msg.update(acked_at=_now_iso(), ack_note=note[:300])
            _write_new(dst, msg)
            src.unlink()
            done.append(mid)
    return done


def ack(addr: str, ids: list[str], note: str = "", qdir: Path | None = None) -> list[str]:
    return _ack_box(_box(check_address(addr, qdir), qdir), ids, note)


def summary(qdir: Path | None = None, now: float | None = None) -> dict:
    """Unread count and oldest age (minutes) per box; never raises."""
    now = time.time() if now is None else now
    root = _qdir(qdir) / "mail"
    res: dict = {}
    try:
        boxes = sorted(p for p in root.iterdir() if p.is_dir() and ADDR_RE.match(p.name)) if root.is_dir() else []
    except OSError as exc:
        return {"?": {"n": 1, "oldest_min": float("inf"), "error": str(exc)[:120]}}
    for box in boxes:
        ages = []
        try:
            files = list((box / "new").glob("*.json")) if (box / "new").is_dir() else []
        except OSError:
            files = []
        for f in files:
            try:
                ages.append(f.stat().st_mtime)
            except OSError:
                continue  # acked meanwhile
        if ages:
            res[box.name] = {"n": len(ages), "oldest_min": max(0.0, (now - min(ages)) / 60.0)}
    return res


def wait(addr: str, timeout: float = 14400.0, interval: float = 30.0, qdir: Path | None = None,
         sync_remote: bool = True) -> int:
    """rc 0: unread mail printed; 3: timeout. Zero model tokens while waiting."""
    addr = check_address(addr, qdir)
    deadline = time.monotonic() + timeout
    while True:
        if sync_remote:
            try:
                sync(qdir=qdir, min_interval=SYNC_MIN_INTERVAL_S)
            except Exception:
                pass  # remote is optional for a local wait
        try:
            rows = inbox(addr, qdir=qdir)
        except RegistryUnreadable:
            rows = []
        if rows:
            _print_rows(addr, rows)
            return 0
        if time.monotonic() >= deadline:
            print(f"MAIL_WAIT_TIMEOUT to={addr}")
            return 3
        time.sleep(max(0.0, min(interval, deadline - time.monotonic())))


# ---------------------------------------------------------------- remote bridge (still.fail <-> office machine)

def _repo(repo: Path | None) -> Path:
    if repo is not None:
        return Path(repo)
    root = HERE.parents[1]
    return root if (root / "scripts/audit_preflight.py").is_file() else (HERE.parent / "auto-research")


def _git(repo: Path, args: list[str], data: bytes | None = None, env: dict | None = None, timeout: int = 60,
         check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git", "-c", "http.sslBackend=openssl"] + args if os.name == "nt" else ["git"] + args
    e = dict(os.environ, GIT_TERMINAL_PROMPT="0", **(env or {}))
    p = subprocess.run(cmd, cwd=str(repo), input=data, capture_output=True, timeout=timeout, env=e,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       stdin=None if data is not None else subprocess.DEVNULL)
    if check and p.returncode:
        raise RuntimeError(f"git {' '.join(args[:2])}: {(p.stderr or p.stdout).decode('utf-8', 'replace')[:200]}")
    return p


def _root_commit(repo: Path, rel: str, payload: bytes, message: str, when: str) -> str:
    """Deterministic for one message (fixed identity and date), so a retried push after a lost acknowledgement
    pushes the same commit and is a no-op instead of a non-fast-forward rejection."""
    blob = _git(repo, ["hash-object", "-w", "--stdin"], data=payload).stdout.decode().strip()
    with tempfile.TemporaryDirectory() as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index"), "GIT_AUTHOR_NAME": "Lei Qian",
               "GIT_AUTHOR_EMAIL": "qlei34151@gmail.com", "GIT_COMMITTER_NAME": "Lei Qian",
               "GIT_COMMITTER_EMAIL": "qlei34151@gmail.com", "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        _git(repo, ["update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}"], env=env)
        tree = _git(repo, ["write-tree"], env=env).stdout.decode().strip()
        return _git(repo, ["commit-tree", tree, "-m", message], env=env).stdout.decode().strip()


def _outbox_pending(qdir: Path | None) -> bool:
    d = _box("remote", qdir) / "new"
    try:
        return d.is_dir() and any(d.glob("*.json"))
    except OSError:
        return True


def push_outbox(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    """Push every unread message of the `remote` box to ar-mail/up/<id>; a pushed one moves to done."""
    box = _box("remote", qdir)
    repo = _repo(repo)
    pushed, errors = [], []
    with _try_lock(_qdir(qdir) / "mail" / ".push.lock") as ok:
        if not ok:
            return {"pushed": [], "errors": [], "busy": True}
        for msg in _read_dir(box / "new"):
            if msg.get("corrupt"):
                errors.append(f"{msg['id']}: corrupt")
                continue
            payload = (json.dumps(msg, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
            when = str(msg.get("sent_at") or "") if re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$",
                                                               str(msg.get("sent_at") or "")) else "2026-01-01T00:00:00Z"
            try:
                sha = _root_commit(repo, f"ar_mail/{msg['id']}.json", payload, f"ar-mail up {msg['id']}", when)
                _git(repo, ["push", remote, f"{sha}:{UP}{msg['id']}"], timeout=90)
            except Exception as exc:
                errors.append(f"{msg['id']}: {str(exc)[:160]}")
                continue
            _ack_box(box, [msg["id"]], f"pushed {sha[:12]}")
            pushed.append(msg["id"])
    return {"pushed": pushed, "errors": errors}


def _seen_path(qdir: Path | None) -> Path:
    return _qdir(qdir) / "mail" / "_remote_seen.json"


def _deliver_down(repo: Path, qdir: Path | None, mid: str, local_ref: str, seen: dict) -> str:
    entries = _git(repo, ["ls-tree", "-r", "-l", local_ref]).stdout.decode("utf-8", "replace").splitlines()
    want = f"ar_mail/{mid}.json"
    if len(entries) != 1 or "\t" not in entries[0] or entries[0].split("\t", 1)[1] != want:
        raise ValueError(f"commit must hold only {want}")
    mode, kind, _sha, size = entries[0].split("\t", 1)[0].split()
    if mode != "100644" or kind != "blob" or not size.isdigit() or int(size) > MAX_BLOB:
        raise ValueError(f"{want}: mode {mode} size {size} not allowed")
    raw = json.loads(_git(repo, ["show", f"{local_ref}:{want}"]).stdout.decode("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("message is not an object")
    asked = _one_line(raw.get("to") or "", 64)
    try:
        to, undeliverable = check_address(asked, qdir), ""
    except ValueError:
        to, undeliverable = "monitor", asked or "(none)"
    sender = _one_line(raw.get("from") or "remote", 50)
    reply = str(raw.get("reply_to") or "")
    msg = make_message(sender if sender.startswith("remote") else "remote/" + sender, to,
                       " ".join(_one_line(raw.get("subject") or "(no subject)", 400).split())[:MAX_SUBJECT] or "(no subject)",
                       str(raw.get("body") or "")[:MAX_BODY],
                       [r for r in (raw.get("refs") if isinstance(raw.get("refs"), list) else [])[:MAX_REFS]
                        if len(_one_line(r, 10 * MAX_REF)) <= MAX_REF],
                       reply if ID_RE.match(reply) else "", origin="remote")
    msg["id"] = mid
    if undeliverable:
        msg["undeliverable_to"] = undeliverable
    box = _box(to, qdir)
    with _box_lock(box):
        _write_new(box / "new" / f"{mid}.json", msg)
    seen[mid] = {"to": to, "at": _now_iso()}
    return to


def pull_remote(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    """Deliver ar-mail/down/<id> messages into their local boxes, then delete the branch. A message for an unknown
    address goes to the monitor so it is not lost. Re-delivery is prevented by _remote_seen.json."""
    repo = _repo(repo)
    seen_p = _seen_path(qdir)
    with _try_lock(seen_p.with_suffix(".lock")) as ok:
        if not ok:
            return {"delivered": [], "deleted": [], "errors": [], "busy": True}
        ls = _git(repo, ["ls-remote", "--heads", remote, DOWN + "*"], timeout=45).stdout.decode("utf-8", "replace")
        refs = [ln.split("\t", 1) for ln in ls.splitlines() if "\t" in ln]
        delivered, errors, deleted = [], [], []
        try:
            seen = json.loads(_read_text(seen_p)) if seen_p.is_file() else {}
        except ValueError:
            seen = {}
        seen = seen if isinstance(seen, dict) else {}
        for _sha, ref in refs:
            ref = ref.strip()
            mid = ref[len(DOWN):]
            if not ID_RE.match(mid):
                errors.append(f"{ref}: bad id")
                continue
            local_ref = f"refs/ar_mail/down/{mid}"
            if mid not in seen:
                try:
                    _git(repo, ["fetch", "--no-tags", "-q", remote, f"+{ref}:{local_ref}"])
                    to = _deliver_down(repo, qdir, mid, local_ref, seen)
                    wq._atomic_write_json(seen_p, seen)
                    delivered.append(f"{mid}->{to}")
                except RegistryUnreadable as exc:
                    errors.append(f"{mid}: retry later ({exc})")
                    continue
                except Exception as exc:
                    errors.append(f"{mid}: {str(exc)[:160]}")
                    continue
            if _git(repo, ["push", remote, "--delete", ref], timeout=60, check=False).returncode == 0:
                deleted.append(mid)
                _git(repo, ["update-ref", "-d", local_ref], check=False)
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30)).strftime("%Y%m%dT")
        if any(k[:9] < cutoff for k in seen):
            wq._atomic_write_json(seen_p, {k: v for k, v in seen.items() if k[:9] >= cutoff})
    return {"delivered": delivered, "deleted": deleted, "errors": errors}


def sync(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin",
         min_interval: float = 0.0) -> dict:
    """Push the outbox whenever it has mail (a local check, no request when empty) and pull remote mail at most
    once per min_interval across all callers (several waiting conversations must not each hit GitHub)."""
    mail = _qdir(qdir) / "mail"
    mail.mkdir(parents=True, exist_ok=True)
    out: dict = {"push": push_outbox(qdir, repo, remote) if _outbox_pending(qdir) else {"pushed": [], "errors": []}}
    stamp = mail / "_last_pull.txt"
    try:
        last = float(_read_text(stamp).strip() or 0) if stamp.exists() else 0.0
    except (OSError, ValueError):
        last = 0.0
    if min_interval and time.time() - last < min_interval:
        out["pull"] = {"delivered": [], "deleted": [], "errors": [], "skipped": True}
        return out
    try:
        out["pull"] = pull_remote(qdir, repo, remote)
        if not out["pull"].get("busy"):
            tmp = stamp.with_name(f".{stamp.name}.{uuid.uuid4().hex[:8]}")
            tmp.write_text(str(time.time()), encoding="utf-8")
            os.replace(tmp, stamp)
    except Exception as exc:  # ls-remote down (offline): the outbox result still stands; retried next call
        out["pull"] = {"delivered": [], "deleted": [], "errors": [f"{type(exc).__name__}: {str(exc)[:160]}"]}
    return out


def patrol_line(qdir: Path | None = None, stale_min: float = 60.0) -> tuple[str, list[str]]:
    """(one MAIL line, alerts) for --full-patrol. Mail for `remote` still unread means it was not pushed yet."""
    s = summary(qdir)
    alerts = [f"MAIL_STALE {a} n={v['n']} oldest={v['oldest_min']:.0f}m" for a, v in s.items()
              if v["oldest_min"] >= stale_min]
    body = " ".join(f"{a}={v['n']}" for a, v in s.items()) or "none"
    return f"MAIL | unread {body}", alerts


def _print_rows(addr: str, rows: list[dict]) -> None:
    print(f"MAIL_INBOX to={addr} unread={sum(1 for r in rows if r.get('state') == 'new')}")
    for r in rows:
        if r.get("corrupt"):
            print(f"- {r['id']} [{r.get('state')}] CORRUPT ({r['corrupt']}): open the file under mail/{addr}/, "
                  f"then ack it")
            continue
        head = f"- {r['id']} [{r.get('state')}] from={_one_line(r.get('from'), 64)} at={r.get('sent_at')}"
        if r.get("reply_to"):
            head += f" reply_to={r['reply_to']}"
        if r.get("undeliverable_to"):
            head += f" (was addressed to unknown {_one_line(r['undeliverable_to'], 64)!r})"
        print(head + f"\n  subject: {_one_line(r.get('subject'), MAX_SUBJECT)}")
        if r.get("body"):
            print("  " + str(r["body"]).replace("\n", "\n  "))
        for ref in r.get("refs") or []:
            print(f"  ref: {_one_line(ref, MAX_REF)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Shared mailbox for conversations of any runtime and the still.fail side")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("send", help="send one message (one matter per message)")
    s.add_argument("--from", dest="sender", required=True, help="your role or lane name")
    s.add_argument("--to", required=True, help="role (" + ", ".join(ROLES) + ") or active lane name")
    s.add_argument("--subject", required=True)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--body", default="")
    g.add_argument("--body-file", default="", help="UTF-8 file with the body (<= 4000 chars)")
    s.add_argument("--ref", action="append", default=[], help="evidence path or link (repeatable)")
    s.add_argument("--reply-to", default="")
    s.add_argument("--no-push", action="store_true", help="to remote: queue only, the next sync pushes it")
    i = sub.add_parser("inbox", help="print unread mail of one address")
    i.add_argument("--to", required=True)
    i.add_argument("--all", action="store_true", help="include handled mail")
    a = sub.add_parser("ack", help="mark mail handled after acting on it")
    a.add_argument("--to", required=True)
    a.add_argument("ids", nargs="+")
    a.add_argument("--note", default="")
    w = sub.add_parser("wait", help="zero-token block until the address has unread mail")
    w.add_argument("--to", required=True)
    w.add_argument("--timeout", type=float, default=14400.0)
    w.add_argument("--interval", type=float, default=30.0)
    w.add_argument("--no-remote", action="store_true", help="do not pull remote mail while waiting")
    sub.add_parser("sync", help="push mail for remote and pull remote mail now")
    sub.add_parser("summary", help="unread count per address")
    args = p.parse_args(argv)
    try:
        if args.cmd in ("send", "ack", "sync") and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
            p.error("mutation requires AUTO_RESEARCH_MODE=explore")
        if args.cmd == "send":
            body = Path(args.body_file).read_text(encoding="utf-8-sig") if args.body_file else args.body
            res = send(args.sender, args.to, args.subject, body, args.ref, args.reply_to, push=not args.no_push)
            print("MAIL_SENT " + " ".join(f"{k}={v}" for k, v in res.items()))
            return 0
        if args.cmd == "inbox":
            rows = inbox(args.to, include_done=args.all)
            if not rows:
                print(f"MAIL_EMPTY to={args.to}")
            else:
                _print_rows(args.to, rows)
            return 0
        if args.cmd == "ack":
            print("MAIL_ACKED " + " ".join(ack(args.to, args.ids, args.note)))
            return 0
        if args.cmd == "wait":
            return wait(args.to, args.timeout, max(5.0, args.interval), sync_remote=not args.no_remote)
        if args.cmd == "sync":
            print("MAIL_SYNC " + json.dumps(sync(), ensure_ascii=False))
            return 0
        if args.cmd == "summary":
            line, alerts = patrol_line()
            print("\n".join([line] + alerts))
            return 0
    except (ValueError, FileNotFoundError, RegistryUnreadable, TimeoutError) as exc:
        print(f"MAIL_ERROR {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
