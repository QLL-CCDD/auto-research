#!/usr/bin/env python3
"""Shared mailbox between conversations of any runtime (Antigravity, Codex) and the still.fail side.

Local mail lives in the shared offline-queue, so every conversation on the office machine reads and writes the
same files whatever runtime it runs on:

    <Q>/mail/<address>/new/<id>.json     unread
    <Q>/mail/<address>/done/<id>.json    handled (ack)

Addresses are the fixed roles below or an active lane name of nv_lanes.json (B, F, D03, NV9 ...). Unknown
addresses are refused so a message is never dropped into a box nobody reads. There is no broadcast.

The address `remote` is the still.fail main conversation. A message to it is also pushed as a single-file root
commit to `refs/heads/ar-mail/up/<id>`; the still.fail side answers on `refs/heads/ar-mail/down/<id>` and `sync`
delivers those into the named local box, then deletes the branch. The repository is public: never put secrets,
credentials or unpublished full manuscripts in a message; give a path instead.

Waiting is zero-token: `wait --to <address>` blocks until the box has unread mail (an Antigravity conversation
keeps it as a background task; it ends and wakes the conversation when mail arrives).
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import wait_job_done as wq  # noqa: E402  (shared queue dir, lock and lane registry)

ROLES = ("idea-manager", "monitor", "auditor", "controller", "upgrade", "remote")
ADDR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
ID_RE = re.compile(r"^\d{8}T\d{6}Z-[a-z0-9]{8}$")
MAX_SUBJECT, MAX_BODY, MAX_REFS = 120, 4000, 8
UP, DOWN = "refs/heads/ar-mail/up/", "refs/heads/ar-mail/down/"
SYNC_MIN_INTERVAL_S = 300.0


def _qdir(qdir: Path | None = None) -> Path:
    return Path(qdir) if qdir is not None else wq.STATE_DIR


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)


def lane_names(qdir: Path | None = None) -> set[str]:
    p = _qdir(qdir) / "nv_lanes.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        rows = raw if isinstance(raw, list) else raw.get("lanes", [])
        return {str(r["name"]) for r in rows if isinstance(r, dict) and r.get("active", True) and r.get("name")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()


def check_address(addr: str, qdir: Path | None = None) -> str:
    addr = (addr or "").strip()
    if addr in ROLES:
        return addr
    if ADDR_RE.match(addr) and addr in lane_names(qdir):
        return addr
    raise ValueError(f"unknown mail address {addr!r}: use a role ({', '.join(ROLES)}) or an active lane name "
                     "of nv_lanes.json")


def _box(addr: str, qdir: Path | None = None) -> Path:
    if not ADDR_RE.match(addr):
        raise ValueError(f"bad address {addr!r}")
    return _qdir(qdir) / "mail" / addr


def _write_new(path: Path, msg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(msg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def make_message(sender: str, to: str, subject: str, body: str, refs: list[str] | None = None,
                 reply_to: str = "", origin: str = "local") -> dict:
    sender, subject, body = sender.strip(), " ".join(subject.split()), body.strip()
    if not sender or len(sender) > 64:
        raise ValueError("--from needs your role or lane name (<=64 chars)")
    if not subject or len(subject) > MAX_SUBJECT:
        raise ValueError(f"subject needs 1..{MAX_SUBJECT} chars: say the one thing this message is about")
    if len(body) > MAX_BODY:
        raise ValueError(f"body is {len(body)} chars (> {MAX_BODY}); write the material to a file and pass --ref")
    refs = [str(r).strip() for r in (refs or []) if str(r).strip()]
    if len(refs) > MAX_REFS:
        raise ValueError(f"at most {MAX_REFS} --ref")
    if reply_to and not ID_RE.match(reply_to):
        raise ValueError("--reply-to takes a message id")
    return {"id": new_id(), "from": sender, "to": to, "subject": subject, "body": body, "refs": refs,
            "reply_to": reply_to, "sent_at": _now_iso(), "origin": origin}


def send(sender: str, to: str, subject: str, body: str = "", refs: list[str] | None = None, reply_to: str = "",
         push: bool = True, qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    to = check_address(to, qdir)
    msg = make_message(sender, to, subject, body, refs, reply_to)
    _write_new(_box(to, qdir) / "new" / f"{msg['id']}.json", msg)
    out = {"id": msg["id"], "to": to, "pushed": False}
    if to == "remote" and push:
        try:
            res = push_outbox(qdir=qdir, repo=repo, remote=remote)
            out["pushed"] = msg["id"] in res["pushed"]
            if not out["pushed"]:
                out["push_error"] = (res["errors"] or ["not pushed"])[0][:200]
        except Exception as exc:  # stays queued; patrol/sync retries
            out["push_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return out


def _read_dir(d: Path) -> list[dict]:
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            m = json.loads(f.read_text(encoding="utf-8-sig"))
            if isinstance(m, dict) and m.get("id") == f.stem:
                out.append(m)
                continue
            out.append({"id": f.stem, "corrupt": "id mismatch or not an object"})
        except (OSError, ValueError) as exc:
            out.append({"id": f.stem, "corrupt": type(exc).__name__})
    return out


def inbox(addr: str, include_done: bool = False, qdir: Path | None = None) -> list[dict]:
    box = _box(check_address(addr, qdir), qdir)
    rows = [dict(m, state="new") for m in _read_dir(box / "new")]
    if include_done:
        rows += [dict(m, state="done") for m in _read_dir(box / "done")]
    return rows


def ack(addr: str, ids: list[str], note: str = "", qdir: Path | None = None) -> list[str]:
    box = _box(check_address(addr, qdir), qdir)
    done = []
    for mid in ids:
        if not ID_RE.match(mid):
            raise ValueError(f"bad message id {mid!r}")
        src, dst = box / "new" / f"{mid}.json", box / "done" / f"{mid}.json"
        if not src.is_file():
            if dst.is_file():
                done.append(mid)  # already handled: idempotent
                continue
            raise FileNotFoundError(f"{mid} is not in {addr}'s inbox")
        try:
            msg = json.loads(src.read_text(encoding="utf-8-sig"))
        except ValueError:
            msg = {"id": mid, "corrupt": True}
        msg.update(acked_at=_now_iso(), ack_note=note[:300])
        _write_new(dst, msg)
        src.unlink()
        done.append(mid)
    return done


def summary(qdir: Path | None = None, now: float | None = None) -> dict:
    """Unread count and oldest age (minutes) per box; never raises."""
    now = time.time() if now is None else now
    root = _qdir(qdir) / "mail"
    res: dict = {}
    try:
        boxes = sorted(p for p in root.iterdir() if p.is_dir() and ADDR_RE.match(p.name)) if root.is_dir() else []
        for box in boxes:
            files = list((box / "new").glob("*.json")) if (box / "new").is_dir() else []
            if files:
                oldest = min(f.stat().st_mtime for f in files)
                res[box.name] = {"n": len(files), "oldest_min": max(0.0, (now - oldest) / 60.0)}
    except OSError as exc:
        res["?"] = {"n": 1, "oldest_min": float("inf"), "error": str(exc)[:120]}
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
        rows = inbox(addr, qdir=qdir)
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
                       stdin=None if data is not None else subprocess.DEVNULL)
    if check and p.returncode:
        raise RuntimeError(f"git {' '.join(args[:2])}: {(p.stderr or p.stdout).decode('utf-8', 'replace')[:200]}")
    return p


def _root_commit(repo: Path, rel: str, payload: bytes, message: str) -> str:
    blob = _git(repo, ["hash-object", "-w", "--stdin"], data=payload).stdout.decode().strip()
    with tempfile.TemporaryDirectory() as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index"), "GIT_AUTHOR_NAME": "Lei Qian",
               "GIT_AUTHOR_EMAIL": "qlei34151@gmail.com", "GIT_COMMITTER_NAME": "Lei Qian",
               "GIT_COMMITTER_EMAIL": "qlei34151@gmail.com"}
        _git(repo, ["update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}"], env=env)
        tree = _git(repo, ["write-tree"], env=env).stdout.decode().strip()
        return _git(repo, ["commit-tree", tree, "-m", message], env=env).stdout.decode().strip()


def push_outbox(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    """Push every unread message of the `remote` box to ar-mail/up/<id>; a pushed one moves to done."""
    box = _box("remote", qdir)
    repo = _repo(repo)
    pushed, errors = [], []
    with wq._state_lock(_qdir(qdir) / "mail_push"):
        for msg in _read_dir(box / "new"):
            if msg.get("corrupt"):
                errors.append(f"{msg['id']}: corrupt")
                continue
            payload = (json.dumps(msg, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
            try:
                sha = _root_commit(repo, f"ar_mail/{msg['id']}.json", payload, f"ar-mail up {msg['id']}")
                _git(repo, ["push", remote, f"{sha}:{UP}{msg['id']}"], timeout=90)
            except Exception as exc:
                errors.append(f"{msg['id']}: {str(exc)[:160]}")
                continue
            ack("remote", [msg["id"]], note=f"pushed {sha[:12]}", qdir=qdir)
            pushed.append(msg["id"])
    return {"pushed": pushed, "errors": errors}


def _seen_path(qdir: Path | None) -> Path:
    return _qdir(qdir) / "mail" / "_remote_seen.json"


def pull_remote(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin") -> dict:
    """Deliver ar-mail/down/<id> messages into their local boxes, then delete the branch. A message for an unknown
    address goes to the monitor so it is not lost. Re-delivery is prevented by _remote_seen.json."""
    repo = _repo(repo)
    ls = _git(repo, ["ls-remote", "--heads", remote, DOWN + "*"], timeout=45).stdout.decode("utf-8", "replace")
    refs = [ln.split("\t", 1) for ln in ls.splitlines() if "\t" in ln]
    delivered, errors, deleted = [], [], []
    seen_p = _seen_path(qdir)
    seen_p.parent.mkdir(parents=True, exist_ok=True)
    with wq._state_lock(seen_p):
        try:
            seen = json.loads(seen_p.read_text(encoding="utf-8")) if seen_p.is_file() else {}
        except ValueError:
            seen = {}
        for sha, ref in refs:
            mid = ref.strip()[len(DOWN):]
            if not ID_RE.match(mid):
                errors.append(f"{ref}: bad id")
                continue
            if mid not in seen:
                try:
                    _git(repo, ["fetch", "--no-tags", "-q", remote, f"+{ref.strip()}:refs/ar_mail/down/{mid}"])
                    names = _git(repo, ["ls-tree", "-r", "--name-only", sha]).stdout.decode().split()
                    if names != [f"ar_mail/{mid}.json"]:
                        raise ValueError(f"commit must hold only ar_mail/{mid}.json, has {names[:3]}")
                    raw = json.loads(_git(repo, ["show", f"{sha}:ar_mail/{mid}.json"]).stdout.decode("utf-8"))
                    to = str(raw.get("to") or "")
                    try:
                        to = check_address(to, qdir)
                    except ValueError:
                        raw["undeliverable_to"], to = to, "monitor"
                    sender = str(raw.get("from") or "remote")
                    msg = make_message(sender if sender.startswith("remote") else "remote/" + sender, to,
                                       str(raw.get("subject") or "(no subject)")[:MAX_SUBJECT],
                                       str(raw.get("body") or "")[:MAX_BODY], list(raw.get("refs") or [])[:MAX_REFS],
                                       str(raw.get("reply_to") or "") if ID_RE.match(str(raw.get("reply_to") or "")) else "",
                                       origin="remote")
                    msg["id"] = mid
                    if raw.get("undeliverable_to"):
                        msg["undeliverable_to"] = raw["undeliverable_to"]
                    _write_new(_box(to, qdir) / "new" / f"{mid}.json", msg)
                    seen[mid] = {"to": to, "at": _now_iso()}
                    wq._atomic_write_json(seen_p, seen)
                    delivered.append(f"{mid}->{to}")
                except Exception as exc:
                    errors.append(f"{mid}: {str(exc)[:160]}")
                    continue
            if _git(repo, ["push", remote, "--delete", ref.strip()], timeout=60, check=False).returncode == 0:
                deleted.append(mid)
                _git(repo, ["update-ref", "-d", f"refs/ar_mail/down/{mid}"], check=False)
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30)).strftime("%Y%m%dT")
        if any(k[:9] < cutoff for k in seen):
            wq._atomic_write_json(seen_p, {k: v for k, v in seen.items() if k[:9] >= cutoff})
    return {"delivered": delivered, "deleted": deleted, "errors": errors}


def sync(qdir: Path | None = None, repo: Path | None = None, remote: str = "origin",
         min_interval: float = 0.0) -> dict:
    """Push the outbox and pull remote mail. With min_interval, callers share one rate limit (several waiting
    conversations must not each hit GitHub every 30 s)."""
    stamp = _qdir(qdir) / "mail" / "_last_sync.txt"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    with wq._state_lock(stamp):
        try:
            last = float(stamp.read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            last = 0.0
        if min_interval and time.time() - last < min_interval:
            return {"skipped": True}
        stamp.write_text(str(time.time()), encoding="utf-8")
    out: dict = {"push": push_outbox(qdir, repo, remote)}
    try:
        out["pull"] = pull_remote(qdir, repo, remote)
    except Exception as exc:  # ls-remote down (offline): the outbox result still stands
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
            print(f"- {r['id']} [{r.get('state')}] CORRUPT ({r['corrupt']}): open the file under mail/{addr}/")
            continue
        head = f"- {r['id']} [{r.get('state')}] from={r.get('from')} at={r.get('sent_at')}"
        if r.get("reply_to"):
            head += f" reply_to={r['reply_to']}"
        print(head + f"\n  subject: {r.get('subject')}")
        if r.get("body"):
            print("  " + str(r["body"]).replace("\n", "\n  "))
        for ref in r.get("refs") or []:
            print(f"  ref: {ref}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Shared mailbox for conversations of any runtime and the still.fail side")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("send", help="send one message (one matter per message)")
    s.add_argument("--from", dest="sender", required=True, help="your role or lane name")
    s.add_argument("--to", required=True, help="role (" + ", ".join(ROLES) + ") or active lane name")
    s.add_argument("--subject", required=True)
    s.add_argument("--body", default="")
    s.add_argument("--body-file", default="", help="UTF-8 file with the body (<= 4000 chars)")
    s.add_argument("--ref", action="append", default=[], help="evidence path or link (repeatable)")
    s.add_argument("--reply-to", default="")
    s.add_argument("--no-push", action="store_true", help="to remote: queue only, patrol pushes it")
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
    except (ValueError, FileNotFoundError) as exc:
        print(f"MAIL_ERROR {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
