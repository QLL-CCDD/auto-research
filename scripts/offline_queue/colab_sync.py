#!/usr/bin/env python3
"""File transfer over an already connected Colab notebook (local CDP port 9222)."""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sys
import uuid
from pathlib import Path

if __package__:
    from . import colab_exec
else:
    import colab_exec


def run_cell0(code_str: str, timeout_s: int = 120) -> str:
    rc, out = colab_exec._run_code_in_cell0(code_str, timeout_s, poll_s=1.5)
    if rc:
        raise RuntimeError(f"Cell 0 failed ({rc}): {out[-180:]}")
    return out


# Keep a single frame below Colab's output clipping threshold.
CHUNK_BYTES = 32768


def cmd_upload(args: argparse.Namespace) -> int:
    raw = Path(args.local_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    remote = str(args.remote_path)
    token = uuid.uuid4().hex
    for start in range(0, max(1, len(raw)), CHUNK_BYTES):
        chunk = raw[start:start + CHUNK_BYTES]
        end = start + len(chunk)
        b64 = base64.b64encode(chunk).decode("ascii")
        code = f"""
import pathlib, base64, hashlib
_dst = pathlib.Path({remote!r})
_dst.parent.mkdir(parents=True, exist_ok=True)
_tmp = _dst.with_name(_dst.name + '.{token}.part')
with _tmp.open({'xb' if not start else 'ab'!r}) as _file:
    _file.write(base64.b64decode({b64!r}))
if _tmp.stat().st_size != {end}:
    raise IOError('upload offset mismatch')
if {end == len(raw)}:
    if hashlib.sha256(_tmp.read_bytes()).hexdigest() != {digest!r}:
        raise IOError('upload digest mismatch')
    _tmp.replace(_dst)
print('ACK', {token!r}, {end})
"""
        if run_cell0(code, timeout_s=60).strip() != f"ACK {token} {end}":
            print(f"UPLOAD_FAILED offset={start}", file=sys.stderr)
            return 1
    print(f"UPLOADED {remote} ({len(raw)} bytes)")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    remote = str(args.remote_path)
    token = uuid.uuid4().hex
    data = bytearray()
    size = digest = None
    while size is None or len(data) < size:
        code = f"""
import base64, pathlib, hashlib
_p = pathlib.Path({remote!r})
if not _p.is_file():
    print('MISSING', {token!r})
else:
    with _p.open('rb') as _f:
        _f.seek({len(data)})
        _chunk = _f.read({CHUNK_BYTES})
    print({token!r}, {len(data)}, _p.stat().st_size,
          hashlib.sha256(_p.read_bytes()).hexdigest() if {not data} else '-',
          base64.b64encode(_chunk).decode('ascii') or '-')
"""
        out = run_cell0(code, timeout_s=60).strip()
        if out == f"MISSING {token}":
            return 2
        parts = out.split()
        if len(parts) != 5 or parts[:2] != [token, str(len(data))]:
            return 1
        if size is None:
            size, digest = int(parts[2]), parts[3]
        chunk = b"" if parts[4] == "-" else base64.b64decode(parts[4], validate=True)
        if len(chunk) != min(CHUNK_BYTES, size - len(data)):
            return 1
        data.extend(chunk)
    if hashlib.sha256(data).hexdigest() != digest:
        return 1
    dst = Path(args.local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{token}.part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    print(f"PULLED {remote} ({len(data)} bytes)")
    return 0


def pull_tail(remote_path: str, local_path: str | Path, max_bytes: int = 0) -> int:
    """Chunked pull of the trailing `max_bytes` of a remote file (or full file when max_bytes <= 0).

    Locks a consistent `[start_offset, end_offset)` byte slice on the first frame so active growing
    log files still pass exact SHA-256 verification without ever overflowing a single Cell 0 stdout.
    """
    if max_bytes <= 0:
        return cmd_pull(argparse.Namespace(remote_path=str(remote_path), local_path=str(local_path)))
    remote = str(remote_path)
    token = uuid.uuid4().hex
    data = bytearray()
    start_offset: int | None = None
    target_len: int | None = None
    digest: str | None = None
    while target_len is None or len(data) < target_len:
        cur_read_offset = 0 if start_offset is None else (start_offset + len(data))
        rem = max_bytes if target_len is None else (target_len - len(data))
        want = min(CHUNK_BYTES, max(0, rem))
        code = f"""
import base64, pathlib, hashlib
_p = pathlib.Path({remote!r})
if not _p.is_file():
    print('MISSING', {token!r})
else:
    _sz = _p.stat().st_size
    if {start_offset is None!r}:
        _start = max(0, _sz - {int(max_bytes)})
        _total = _sz - _start
        with _p.open('rb') as _f:
            _f.seek(_start)
            _all = _f.read(_total)
        _dg = hashlib.sha256(_all).hexdigest()
        _chunk = _all[:{want}]
        print({token!r}, _start, _total, _dg, base64.b64encode(_chunk).decode('ascii') or '-')
    else:
        with _p.open('rb') as _f:
            _f.seek({cur_read_offset})
            _chunk = _f.read({want})
        print({token!r}, {start_offset}, {target_len}, '-', base64.b64encode(_chunk).decode('ascii') or '-')
"""
        out = run_cell0(code, timeout_s=60).strip()
        if out == f"MISSING {token}":
            return 2
        parts = out.split()
        if len(parts) != 5 or parts[0] != token:
            return 1
        if start_offset is None:
            start_offset, target_len, digest = int(parts[1]), int(parts[2]), parts[3]
        elif int(parts[1]) != start_offset or int(parts[2]) != target_len:
            return 1
        chunk = b"" if parts[4] == "-" else base64.b64decode(parts[4], validate=True)
        expected_chunk = min(CHUNK_BYTES, target_len - len(data))
        if len(chunk) != expected_chunk:
            return 1
        data.extend(chunk)
    if hashlib.sha256(data).hexdigest() != digest:
        return 1
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{token}.part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    pe = sub.add_parser("exec")
    pe.add_argument("code")
    pe.add_argument("--timeout", type=int, default=120)
    pu = sub.add_parser("upload")
    pu.add_argument("local_path")
    pu.add_argument("remote_path")
    pp = sub.add_parser("pull")
    pp.add_argument("remote_path")
    pp.add_argument("local_path")
    args = ap.parse_args()
    if args.cmd != "inspect" and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote operations require AUTO_RESEARCH_MODE=explore")
    if args.cmd in ("inspect", "exec"):
        return colab_exec.main(["status"] if args.cmd == "inspect" else ["exec", args.code, "--timeout", str(args.timeout)])
    return (cmd_upload if args.cmd == "upload" else cmd_pull)(args)


if __name__ == "__main__":
    sys.exit(main())
