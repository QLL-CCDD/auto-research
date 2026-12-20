"""Lightweight reliable SSH/SFTP wrapper for l40s-1 (direct paramiko SSH/SFTP first, lab 4090 jump fallback)."""
from __future__ import annotations

import argparse
import base64
import errno
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HOST = "t4n1a4g6-nsbv231r.ah02restapi.gpufree.cn"
PORT = "30022"
USER = "t4n1a4g6-nsbv231r.root"
HERE = Path(__file__).resolve().parent


def _load_l40s_pw() -> str:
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


class CommandDispatchedError(RuntimeError):
    """Remote command was already sent; outcome/receipt is unknown so callers must NOT blindly re-dispatch."""


class RemoteCommandError(RuntimeError):
    """Remote command ran to completion and exited with a non-zero return code."""

    def __init__(self, returncode: int, stdout: str = "", stderr: str = "", message: str = ""):
        self.returncode = int(returncode)
        self.stdout = stdout
        self.stderr = stderr
        detail = message or f"remote command exited with rc={self.returncode}"
        if stderr.strip():
            detail += f": {stderr.strip()[:200]}"
        super().__init__(detail)


def _direct_disabled() -> bool:
    return os.environ.get("L40S_FORCE_JUMP", "").strip().lower() in ("1", "true", "yes")


def _connect_direct(timeout: int = 15):
    import paramiko  # lazy import so jump fallback works when paramiko is absent

    pw = _load_l40s_pw()
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(
        HOST,
        port=int(PORT),
        username=USER,
        password=pw,
        timeout=max(5, min(20, int(timeout))),
        banner_timeout=20,
        auth_timeout=15,
        allow_agent=False,
        look_for_keys=False,
    )
    return cli


def _exec_channel_output(cli, shell_cmd: str, timeout: int) -> tuple[str, str, int]:
    # Pre-dispatch phase: transport/session errors here are safe for fallback.
    transport = cli.get_transport()
    if transport is None or not transport.is_active():
        raise RuntimeError("SSH transport inactive")
    chan = transport.open_session(timeout=max(5, min(20, int(timeout))))
    dispatched = False
    try:
        chan.settimeout(float(timeout))
        # Mark dispatched BEFORE exec_command: if the SSH exec request reaches the server
        # and the connection drops before paramiko receives the reply, we must NOT replay via jump.
        dispatched = True
        chan.exec_command(shell_cmd)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        deadline = time.monotonic() + max(1.0, float(timeout))
        while True:
            got_data = False
            if chan.recv_ready():
                chunk = chan.recv(65536)
                if chunk:
                    out_chunks.append(chunk)
                    got_data = True
            if chan.recv_stderr_ready():
                chunk = chan.recv_stderr(65536)
                if chunk:
                    err_chunks.append(chunk)
                    got_data = True
            if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                break
            if time.monotonic() >= deadline:
                raise CommandDispatchedError(f"direct SSH command timed out after {timeout}s (outcome unknown)")
            if not got_data:
                time.sleep(0.05)
        while chan.recv_ready():
            chunk = chan.recv(65536)
            if not chunk:
                break
            out_chunks.append(chunk)
        while chan.recv_stderr_ready():
            chunk = chan.recv_stderr(65536)
            if not chunk:
                break
            err_chunks.append(chunk)
        rc = chan.recv_exit_status()
        if rc < 0:
            raise CommandDispatchedError("direct SSH connection lost before exit status was received")
        return (
            b"".join(out_chunks).decode("utf-8", errors="replace"),
            b"".join(err_chunks).decode("utf-8", errors="replace"),
            rc,
        )
    except CommandDispatchedError:
        raise
    except Exception as exc:
        if dispatched:
            raise CommandDispatchedError(
                f"direct SSH transport failed after command dispatch: {type(exc).__name__}: {str(exc)[:160]}"
            ) from exc
        raise
    finally:
        try:
            chan.close()
        except Exception:
            pass


def _run_remote_direct(b64_cmd: str, timeout: int = 90, check: bool = True) -> str:
    cli = _connect_direct(timeout=min(20, timeout))
    try:
        out, err, rc = _exec_channel_output(cli, f"echo {b64_cmd} | base64 -d | bash -l", timeout=timeout)
        if err.strip():
            sys.stderr.write(err)
        if check and rc != 0:
            raise RemoteCommandError(rc, out, err)
        return out
    finally:
        try:
            cli.close()
        except Exception:
            pass


def _run_remote_once(
    b64_cmd: str,
    timeout: int = 90,
    check: bool = True,
    allow_fallback_after_dispatch: bool = False,
) -> str:
    errors: list[str] = []
    if not _direct_disabled():
        try:
            return _run_remote_direct(b64_cmd, timeout=timeout, check=check)
        except RemoteCommandError:
            raise
        except CommandDispatchedError as exc:
            if not allow_fallback_after_dispatch:
                raise
            errors.append(f"[direct] {type(exc).__name__}: {str(exc)[:160]}")
        except Exception as exc:
            errors.append(f"[direct] {type(exc).__name__}: {str(exc)[:160]}")

    pw = _load_l40s_pw()
    sent_tag = "__L40S_SENT__"
    exit_tag = "__L40S_EXIT_CODE__="
    timeout_tag = "__L40S_DISPATCHED_TIMEOUT__"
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
        "echo {b64_cmd} | base64 -d | bash -l; printf '\\n{exit_tag}%d\\n' $?",
    ])
else:
    buf = b""
    sent = False
    timed_out = False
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
                    sys.stdout.write("{sent_tag}\\n")
                    sys.stdout.flush()
            except OSError:
                break
        else:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid != 0:
                break
    else:
        timed_out = True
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
    if timed_out and sent:
        out += "\\n{timeout_tag}\\n"
    sys.stdout.write(out)
"""
    jumps = [
        ("4090-A", "python3"),
        ("4090-D", "python3"),
        ("4090-C", "python3"),
    ]
    for jhost, jpy in jumps:
        try:
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                    jhost,
                    f"{jpy} -",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                input=remote_py,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 30,
            )
            raw_out = proc.stdout or ""
            was_sent = sent_tag in raw_out
            if proc.returncode == 0:
                if proc.stderr.strip():
                    sys.stderr.write(proc.stderr)
                if timeout_tag in raw_out:
                    if not allow_fallback_after_dispatch:
                        raise CommandDispatchedError(f"[{jhost}] remote command timed out after dispatch (outcome unknown)")
                    errors.append(f"[{jhost}] dispatched timeout")
                    continue
                rc_val: int | None = None
                lines = [ln for ln in raw_out.splitlines(keepends=True) if ln.strip() != sent_tag]
                for idx in range(len(lines) - 1, -1, -1):
                    s = lines[idx].strip()
                    if s.startswith(exit_tag):
                        raw_rc = s[len(exit_tag):].strip()
                        if raw_rc.lstrip("-").isdigit():
                            rc_val = int(raw_rc)
                            del lines[idx]
                            break
                clean_out = "".join(lines)
                if rc_val is not None:
                    if check and rc_val != 0:
                        raise RemoteCommandError(rc_val, clean_out, proc.stderr)
                    return clean_out
                if was_sent and not allow_fallback_after_dispatch:
                    raise CommandDispatchedError(
                        f"[{jhost}] remote command sent to l40s-1 but lost exit marker (outcome unknown)"
                    )
                errors.append(f"[{jhost}] missing remote exit marker: {clean_out.strip()[:140]}")
                continue
            if was_sent and not allow_fallback_after_dispatch:
                raise CommandDispatchedError(
                    f"[{jhost} rc={proc.returncode}] jump failed after command was sent to l40s-1 (outcome unknown)"
                )
            errors.append(f"[{jhost} rc={proc.returncode}] {proc.stderr.strip()[:160]}")
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            if (sent_tag in partial or timeout_tag in partial) and not allow_fallback_after_dispatch:
                raise CommandDispatchedError(
                    f"[{jhost}] subprocess timed out after command was sent to l40s-1 (outcome unknown)"
                ) from exc
            errors.append(f"[{jhost}] TimeoutExpired: {str(exc)[:160]}")
        except (RemoteCommandError, CommandDispatchedError):
            raise
        except Exception as exc:
            errors.append(f"[{jhost}] {type(exc).__name__}: {str(exc)[:160]}")
    raise RuntimeError(f"L40S exec failed: {'; '.join(errors)}")


def run_remote(
    cmd: str,
    timeout: int = 90,
    check: bool = True,
    allow_fallback_after_dispatch: bool = False,
) -> str:
    b64_cmd = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
    if len(b64_cmd) <= 50000:
        return _run_remote_once(
            b64_cmd,
            timeout=timeout,
            check=check,
            allow_fallback_after_dispatch=allow_fallback_after_dispatch,
        )
    # Chunk large payloads cleanly via /tmp file to stay well below MAX_ARG_STRLEN
    tmp_id = f"/tmp/_l40s_{abs(hash(b64_cmd)) % 1000000}.b64"
    _run_remote_once(base64.b64encode(f"rm -f {tmp_id}".encode()).decode("ascii"), timeout=30, check=True)
    chunk_size = 40000
    for i in range(0, len(b64_cmd), chunk_size):
        chunk = b64_cmd[i : i + chunk_size]
        step = f"printf '%s' '{chunk}' >> {tmp_id}"
        _run_remote_once(base64.b64encode(step.encode()).decode("ascii"), timeout=30, check=True)
    exec_step = f"base64 -d {tmp_id} | bash -l; rc=$?; rm -f {tmp_id}; exit $rc"
    return _run_remote_once(
        base64.b64encode(exec_step.encode()).decode("ascii"),
        timeout=timeout,
        check=check,
        allow_fallback_after_dispatch=allow_fallback_after_dispatch,
    )


def _upload_file_direct(local_path: Path, remote_path: str, timeout: int = 90) -> str:
    cli = _connect_direct(timeout=20)
    sftp = None
    try:
        parent = str(Path(remote_path).parent).replace("\\", "/")
        if parent and parent != ".":
            _, err, rc = _exec_channel_output(cli, f"mkdir -p {shlex.quote(parent)}", timeout=20)
            if rc != 0:
                raise RuntimeError(f"mkdir -p {parent} failed (rc={rc}): {err.strip()[:160]}")
        sftp = cli.open_sftp()
        sftp.get_channel().settimeout(float(timeout))
        tmp_remote = f"{remote_path}.tmp.{os.getpid()}.{int(time.time() * 1000)}"
        try:
            sftp.put(str(local_path), tmp_remote)
            try:
                sftp.posix_rename(tmp_remote, remote_path)
            except OSError:
                try:
                    sftp.remove(remote_path)
                except OSError:
                    pass
                sftp.rename(tmp_remote, remote_path)
        except Exception:
            try:
                sftp.remove(tmp_remote)
            except Exception:
                pass
            raise
        size = local_path.stat().st_size
        return f"UPLOADED {local_path} -> {remote_path} ({size} bytes, direct-sftp)"
    finally:
        if sftp is not None:
            try:
                sftp.close()
            except Exception:
                pass
        try:
            cli.close()
        except Exception:
            pass


def upload_file(local_path: Path, remote_path: str) -> str:
    if not _direct_disabled():
        try:
            return _upload_file_direct(local_path, remote_path)
        except Exception:
            pass
    raw = local_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    # Write via base64 chunks cleanly over SSH (check=True ensures silent drops raise)
    parent = str(Path(remote_path).parent).replace("\\", "/")
    q_parent = shlex.quote(parent)
    q_remote = shlex.quote(remote_path)
    cmd = f"mkdir -p {q_parent} && cat <<'__B64_EOF__' | base64 -d > {q_remote}\n{b64}\n__B64_EOF__\nls -lh {q_remote}"
    return run_remote(cmd, timeout=90, check=True)


def _download_file_direct(remote_path: str, local_path: Path, timeout: int = 120) -> str:
    cli = _connect_direct(timeout=20)
    sftp = None
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    try:
        sftp = cli.open_sftp()
        sftp.get_channel().settimeout(float(timeout))
        # Distinguish genuine remote ENOENT (via sftp.stat) from local temp-file OSError
        try:
            sftp.stat(remote_path)
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) or getattr(exc, "errno", None) == errno.ENOENT:
                raise FileNotFoundError(f"Remote file not found on l40s-1: {remote_path}") from exc
            raise
        try:
            sftp.get(remote_path, str(tmp))
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SFTP transfer failed for existing remote file {remote_path}: {exc}") from exc
        tmp.replace(local_path)
        size = local_path.stat().st_size
        return f"DOWNLOADED {remote_path} -> {local_path} ({size} bytes, direct-sftp)"
    finally:
        if sftp is not None:
            try:
                sftp.close()
            except Exception:
                pass
        try:
            cli.close()
        except Exception:
            pass


def download_file(remote_path: str, local_path: Path) -> str:
    if not _direct_disabled():
        try:
            return _download_file_direct(remote_path, local_path)
        except FileNotFoundError:
            raise
        except Exception:
            pass
    marker = "__B64_DL_BEGIN__"
    end_marker = "__B64_DL_END__"
    enoent_marker = "__B64_DL_ENOENT__"
    q_remote = shlex.quote(remote_path)
    out = run_remote(
        f"if [ ! -e {q_remote} ]; then printf '{enoent_marker}\\n'; exit 0; fi; "
        f"printf '{marker}\\n' && base64 -w0 {q_remote} && printf '\\n{end_marker}\\n'",
        timeout=120,
        check=True,
        allow_fallback_after_dispatch=True,
    )
    if enoent_marker in out:
        raise FileNotFoundError(f"Remote file not found on l40s-1: {remote_path}")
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
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote operations require AUTO_RESEARCH_MODE=explore")
    try:
        if args.act == "exec":
            print(run_remote(args.cmd, timeout=args.timeout))
        elif args.act == "upload":
            print(upload_file(Path(args.local), args.remote))
        elif args.act == "download":
            print(download_file(args.remote, Path(args.local)))
    except RemoteCommandError as exc:
        if exc.stdout:
            sys.stdout.write(exc.stdout)
        print(f"L40S_REMOTE_ERROR: {exc}", file=sys.stderr)
        sys.exit(exc.returncode or 1)


if __name__ == "__main__":
    main()
