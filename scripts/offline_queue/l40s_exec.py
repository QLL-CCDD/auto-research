"""Lightweight reliable SSH/SFTP wrapper for l40s-1 (via 4090_first_use jump)."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path
import subprocess
import sys

HOST = "t4n1a4g6-nsbv231r.ah02restapi.gpufree.cn"
PORT = "30022"
USER = "t4n1a4g6-nsbv231r.root"
HERE = Path(__file__).resolve().parent


def _load_l40s_pw() -> str:
    import os
    env_pw = os.environ.get("L40S_SSH_PASSWORD", "").strip()
    if env_pw:
        return env_pw
    for cand in (
        HERE / ".l40s_secret",
        Path(r"C:\Users\33539\Desktop\auto\offline-queue\.l40s_secret"),
        Path.home() / ".l40s_secret",
    ):
        if cand.is_file():
            pw = cand.read_text(encoding="utf-8", errors="ignore").strip()
            if pw:
                return pw
    raise RuntimeError("Missing L40S password: set L40S_SSH_PASSWORD or create offline-queue/.l40s_secret")


def _run_remote_once(b64_cmd: str, timeout: int = 90) -> str:
    pw = _load_l40s_pw()
    remote_py = f"""
import os, pty, select, time, sys

pid, fd = pty.fork()
if pid == 0:
    os.execvp("ssh", [
        "ssh", "-p", {PORT!r},
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        f"{USER}@{HOST}",
        "echo {b64_cmd} | base64 -d | bash -l",
    ])
else:
    buf = b""
    sent = False
    t0 = time.time()
    while time.time() - t0 < {timeout}:
        r, _, _ = select.select([fd], [], [], 0.3)
        if fd in r:
            try:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                buf += chunk
                if (not sent) and (b"password:" in buf.lower()):
                    os.write(fd, ({pw!r} + "\\n").encode())
                    sent = True
            except OSError:
                break
        else:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid != 0:
                break
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    out = buf.decode("utf-8", errors="replace")
    idx = out.find("password:")
    if idx != -1:
        nl = out.find("\\n", idx)
        if nl != -1:
            out = out[nl + 1:]
    sys.stdout.write(out)
"""
    jumps = [
        ("4090_first_use", "/root/miniconda3/envs/sim311/bin/python"),
        ("qianlei-2", "/root/miniconda3/bin/python"),
        ("4090-A", "python3"),
    ]
    last_err = ""
    for jhost, jpy in jumps:
        try:
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                    jhost,
                    f"{jpy} -",
                ],
                input=remote_py,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 25,
            )
            if proc.returncode == 0:
                if proc.stderr.strip():
                    sys.stderr.write(proc.stderr)
                return proc.stdout
            last_err = f"[{jhost} rc={proc.returncode}] {proc.stderr.strip()}"
        except Exception as exc:
            last_err = f"[{jhost}] {exc}"
    raise RuntimeError(f"All jumps failed: {last_err}")


def run_remote(cmd: str, timeout: int = 90) -> str:
    b64_cmd = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
    if len(b64_cmd) <= 50000:
        return _run_remote_once(b64_cmd, timeout=timeout)
    # Chunk large payloads cleanly via /tmp file to stay well below MAX_ARG_STRLEN
    tmp_id = f"/tmp/_l40s_{abs(hash(b64_cmd)) % 1000000}.b64"
    _run_remote_once(base64.b64encode(f"rm -f {tmp_id}".encode()).decode("ascii"), timeout=30)
    chunk_size = 40000
    for i in range(0, len(b64_cmd), chunk_size):
        chunk = b64_cmd[i : i + chunk_size]
        step = f"printf '%s' '{chunk}' >> {tmp_id}"
        _run_remote_once(base64.b64encode(step.encode()).decode("ascii"), timeout=30)
    exec_step = f"base64 -d {tmp_id} | bash -l; rc=$?; rm -f {tmp_id}; exit $rc"
    return _run_remote_once(base64.b64encode(exec_step.encode()).decode("ascii"), timeout=timeout)


def upload_file(local_path: Path, remote_path: str) -> str:
    raw = local_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    # Write via base64 chunks cleanly over SSH
    parent = str(Path(remote_path).parent).replace("\\", "/")
    cmd = f"mkdir -p {parent} && cat <<'__B64_EOF__' | base64 -d > {remote_path}\n{b64}\n__B64_EOF__\nls -lh {remote_path}"
    return run_remote(cmd, timeout=90)


def download_file(remote_path: str, local_path: Path) -> str:
    marker = "__B64_DL_BEGIN__"
    end_marker = "__B64_DL_END__"
    out = run_remote(f"printf '{marker}\\n' && base64 -w0 {remote_path} && printf '\\n{end_marker}\\n'", timeout=120)
    if marker not in out or end_marker not in out:
        raise RuntimeError(f"Failed to download {remote_path}: {out[:400]}")
    b64_payload = out.split(marker, 1)[1].split(end_marker, 1)[0].strip()
    raw = base64.b64decode("".join(b64_payload.split()))
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(local_path)
    return f"DOWNLOADED {remote_path} -> {local_path} ({len(raw)} bytes)"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="act", required=True)
    p_ex = sub.add_parser("exec")
    p_ex.add_argument("cmd")
    p_ex.add_argument("--timeout", type=int, default=90)
    p_up = sub.add_parser("upload")
    p_up.add_argument("local")
    p_up.add_argument("remote")
    p_dl = sub.add_parser("download")
    p_dl.add_argument("remote")
    p_dl.add_argument("local")
    args = ap.parse_args()
    import os
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote operations require AUTO_RESEARCH_MODE=explore")
    if args.act == "exec":
        print(run_remote(args.cmd, timeout=args.timeout))
    elif args.act == "upload":
        print(upload_file(Path(args.local), args.remote))
    elif args.act == "download":
        print(download_file(args.remote, Path(args.local)))


if __name__ == "__main__":
    main()
