"""Per-topic transaction and evidence paths for the general controller."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from controller_paths import CODE_REL, RUNTIME_REL, find_repo_root, runtime_root
from plan_gate import read_object
from plan_science import description
from plan_strategy import digest


TOPIC = re.compile(r"(NV[1-9]\d*)-(\d{2,})\Z")
LEGACY = {f"NV10-{i:02d}" for i in range(1, 6)}


def direction(topic):
    match = TOPIC.fullmatch(topic)
    if (match is None or topic in LEGACY or int(match[2]) < 1
            or f"{int(match[2]):02d}" != match[2]):
        raise ValueError("expected a canonical new NV topic, excluding the existing A2R five lines")
    return match[1]


def scoped(root, path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("missing repository-relative path")
    relative = Path(path)
    if relative.is_absolute() or relative.drive or ".." in relative.parts or "\\" in path or "#" in path:
        raise ValueError("use a contained repository-relative path with forward slashes")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()) or candidate == root.resolve():
        raise ValueError("path escapes the repository")
    return candidate


def evidence(root, ref, scopes):
    if not description(ref, {"path", "sha256"}):
        raise ValueError("evidence requires a relative path and exact SHA-256")
    path = scoped(root, ref["path"])
    if not any(path.is_relative_to(folder) for folder in scopes):
        raise ValueError("evidence does not belong to this topic or its isolated attempt")
    raw = path.read_bytes()
    if not raw.strip() or digest(raw) != ref["sha256"]:
        raise ValueError("topic evidence missing, empty, or changed: " + ref["path"])
    return raw


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def atomic(path, raw):
    if path.resolve() != path:
        raise ValueError("refusing to write through a redirected controller path")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(prefix=".general-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    finally:
        if os.path.exists(staging):
            os.unlink(staging)


def immutable(path, raw):
    if path.exists():
        if path.resolve() != path or path.read_bytes() != raw:
            raise ValueError("immutable controller artifact already exists with conflicting content")
    else:
        atomic(path, raw)


@contextmanager
def lock(path):
    if path.resolve() != path:
        raise ValueError("refusing a redirected topic transaction lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def ledger_record(repository, topic):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(repository / "scripts" / "ledger_cli.py"),
         "status", "--id", topic, "--json"],
        cwd=repository, capture_output=True, timeout=20, check=False)
    if result.returncode:
        raise ValueError("topic is not verifiable through ledger_cli status")
    return read_object(result.stdout)
