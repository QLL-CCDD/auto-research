#!/usr/bin/env python3
r"""
Zero-LLM-Token Event-Driven Remote Job Watcher & Cached L40S Status (`wait_job_done.py`)

核心目的（砍掉 65%–75% 后台空转 Token）：
  1. 彻底替代各执行对话（NV1~NV5 等）在排队/运行期间每 25–30 分钟盲唤醒一次 LLM 的 `schedule` 定时器。
  2. 提供跨对话共享的 45 秒本地队列快照缓存 `offline-queue/l40s_queue_cache.json`（避免多窗口并发跨跳板 SSH，
     让 `--l40s-status` 在 <0.1s ~ 5s 内同步返回，配合 `WaitMsBeforeAsync=10000` 彻底消灭 `manage_task` 裂变）。
  3. 提供阻塞式单次完赛唤醒：挂在后台（`WaitMsBeforeAsync=1000`）时期间消耗 **0 LLM Token**，
     仅当目标 `l40s-1` 队列任务不再处于 `pending/running` 或直连 GPU 节点产出结果 JSON / PID 退出那一刻才退出，
     由系统底层一次性精准唤醒 Agent 收果！

用法：
  # 1) 单次秒查 l40s-1 队列（45s 共享缓存，WaitMsBeforeAsync=10000 100% 同步返回）
  python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --l40s-status

  # 2) 零 Token 阻塞等待 l40s-1 队列某任务完赛（后台挂起 WaitMsBeforeAsync=1000, NotificationTimeoutSeconds=14400）
  python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --l40s-job p118_nv2_cq_regret_tier1

  # 3) 零 Token 阻塞等待直连 GPU（如 4090-C / 4090-D）远端 nohup 任务产出 JSON 或 PID 结束
  python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --ssh-host 4090-C --pid 12345 --remote-json /tmp/res.json
"""
from __future__ import annotations

import argparse
import base64
import calendar
from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_ENV_QUEUE_DIR = os.environ.get("AUTO_RESEARCH_QUEUE_DIR", "").strip()
if _ENV_QUEUE_DIR:
    STATE_DIR = Path(_ENV_QUEUE_DIR).resolve()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
else:
    SHARED_STATE_DIR = Path(r"C:\Users\33539\Desktop\auto\offline-queue")
    STATE_DIR = SHARED_STATE_DIR if SHARED_STATE_DIR.is_dir() else HERE
CACHE_FILE = STATE_DIR / "l40s_queue_cache.json"
LOCK_FILE = STATE_DIR / ".l40s_cache.lock"
SLOT_LOCK_FILE = STATE_DIR / ".l40s_slot.lock"
SLOT_WATERMARK_FILE = STATE_DIR / ".l40s_last_slot.txt"
FAST_JUMP_FILE = STATE_DIR / ".fast_jump_host.txt"
COLAB_ACTIVE_JOB_FILE = Path(r"C:\Users\33539\Desktop\auto\colab-grabber\state\active_colab_job.json")

L40S_HOST = "t4n1a4g6-nsbv231r.ah02restapi.gpufree.cn"
L40S_PORT = "30022"
L40S_USER = "t4n1a4g6-nsbv231r.root"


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

JUMPS = [
    ("4090-A", "python3"),
    ("4090-D", "python3"),
    ("4090-C", "python3"),
]

QUEUE_LINE_RE = re.compile(r"^\s*\[(\w+)\s*\]\s+(P\d+)\s+(\S+)\s+\|\s+([^|]+)\|\s+(.*)$")


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _ordered_jumps() -> list[tuple[str, str]]:
    if FAST_JUMP_FILE.exists():
        try:
            pref = FAST_JUMP_FILE.read_text(encoding="utf-8").strip()
            ordered = [j for j in JUMPS if j[0] == pref] + [j for j in JUMPS if j[0] != pref]
            return ordered
        except OSError:
            pass
    return list(JUMPS)


class _L40SRemoteExitError(RuntimeError):
    """Remote command executed on l40s-1 and exited non-zero; do not silently mask via jump retries."""


def _exec_l40s_direct(b64_cmd: str, timeout: int = 25) -> str:
    import paramiko  # lazy import so jump fallback works when paramiko is absent

    l40s_pw = _load_l40s_pw()
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(
        L40S_HOST,
        port=int(L40S_PORT),
        username=L40S_USER,
        password=l40s_pw,
        timeout=max(5, min(15, int(timeout))),
        banner_timeout=20,
        auth_timeout=15,
        allow_agent=False,
        look_for_keys=False,
    )
    try:
        transport = cli.get_transport()
        if transport is None or not transport.is_active():
            raise RuntimeError("SSH transport inactive")
        chan = transport.open_session(timeout=max(5, min(15, int(timeout))))
        try:
            chan.settimeout(float(timeout))
            chan.exec_command(f"echo {b64_cmd} | base64 -d | bash -l")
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
                    raise TimeoutError(f"direct SSH command timed out after {timeout}s")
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
            out = b"".join(out_chunks).decode("utf-8", errors="replace")
            err_txt = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
            if rc < 0:
                raise RuntimeError("direct SSH connection dropped before exit status")
            if rc != 0:
                raise _L40SRemoteExitError(f"direct remote rc={rc}: {(err_txt or out.strip())[:160]}")
            if not out.strip() and err_txt:
                raise RuntimeError(err_txt[:160])
            return out
        finally:
            try:
                chan.close()
            except Exception:
                pass
    finally:
        try:
            cli.close()
        except Exception:
            pass


def _exec_l40s(cmd: str, timeout: int = 25) -> str:
    b64_cmd = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
    inner_fail_tokens = (
        "could not resolve hostname",
        "temporary failure in name resolution",
        "connection timed out",
        "connection refused",
        "no route to host",
        "kex_exchange_identification",
        "permission denied",
    )
    errors: list[str] = []
    force_jump = os.environ.get("L40S_FORCE_JUMP", "").strip().lower() in ("1", "true", "yes")
    if not force_jump:
        try:
            direct_out = _exec_l40s_direct(b64_cmd, timeout=timeout)
            out_low = (direct_out or "").lower()
            has_inner_err = any(tok in out_low for tok in inner_fail_tokens) and not any(
                QUEUE_LINE_RE.match(ln) for ln in (direct_out or "").splitlines()
            )
            if direct_out.strip() and not has_inner_err:
                return direct_out
            errors.append(f"[direct] {(direct_out.strip() if has_inner_err else 'empty output')[:140]}")
        except _L40SRemoteExitError:
            raise
        except Exception as exc:
            errors.append(f"[direct] {type(exc).__name__}: {str(exc)[:140]}")

    l40s_pw = _load_l40s_pw()
    remote_py = f"""
import os, pty, select, time, sys
pid, fd = pty.fork()
if pid == 0:
    os.execvp("ssh", [
        "ssh", "-p", {L40S_PORT!r},
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=10",
        f"{L40S_USER}@{L40S_HOST}",
        "echo {b64_cmd} | base64 -d | bash -l",
    ])
else:
    buf = b""
    sent = False
    t0 = time.time()
    while time.time() - t0 < {timeout}:
        r, _, _ = select.select([fd], [], [], 0.25)
        if fd in r:
            try:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                buf += chunk
                if (not sent) and (b"password:" in buf.lower()):
                    os.write(fd, ({l40s_pw!r} + "\\n").encode())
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
    for jhost, jpy in _ordered_jumps():
        try:
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                    jhost, f"{jpy} -",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                input=remote_py,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 25,
            )
            out_low = (proc.stdout or "").lower()
            has_inner_err = any(tok in out_low for tok in inner_fail_tokens) and not any(
                QUEUE_LINE_RE.match(ln) for ln in (proc.stdout or "").splitlines()
            )
            if proc.returncode == 0 and proc.stdout.strip() and not has_inner_err:
                try:
                    FAST_JUMP_FILE.write_text(jhost, encoding="utf-8")
                except OSError:
                    pass
                return proc.stdout
            err_msg = proc.stdout.strip() if has_inner_err else proc.stderr.strip()
            errors.append(f"[{jhost} rc={proc.returncode}] {err_msg[:120]}")
        except Exception as exc:
            errors.append(f"[{jhost}] {type(exc).__name__}: {str(exc)[:100]}")
    raise RuntimeError(f"L40S exec failed: {'; '.join(errors)}")


def probe_l40s_health(max_cache_age_s: float = 300.0) -> dict:
    """P1-07: layered L40S health probe recording jump_used, jump_errors, cache_age_s, last_verified_at.

    When all jumps fail or cache is stale, explicitly reports status='UNKNOWN', schedulable=False,
    allow_redispatch_inflight=False (NEVER reports failure as idle and NEVER re-dispatches in-flight jobs).
    """
    now = time.time()
    cache_age = None
    last_verified = ""
    if CACHE_FILE.is_file():
        try:
            c = json.loads(CACHE_FILE.read_text(encoding="utf-8-sig"))
            ts = float(c.get("ts") or 0)
            if ts > 0:
                cache_age = round(max(0.0, now - ts), 1)
                last_verified = str(c.get("updated_iso") or "")
        except (OSError, ValueError):
            pass
    try:
        live = l40s_live_counts()
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "UNKNOWN",
            "schedulable": False,
            "allow_redispatch_inflight": False,
            "cache_age_s": cache_age,
            "last_verified_at": last_verified,
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }
    if live is None:
        return {
            "status": "UNKNOWN",
            "schedulable": False,
            "allow_redispatch_inflight": False,
            "cache_age_s": cache_age,
            "last_verified_at": last_verified,
            "error": "all L40S jump hosts unreachable or queue unreadable",
        }
    if not live.get("daemon_alive"):
        return {
            "status": "DEGRADED",
            "schedulable": False,
            "allow_redispatch_inflight": False,
            "cache_age_s": 0.0,
            "last_verified_at": time.strftime("%Y-%m-%d %H:%M:%S CST", time.localtime(now)),
            "error": f"daemon_alive=False pid={live.get('daemon_pid', '-')}",
            "live": live,
        }
    return {
        "status": "AVAILABLE",
        "schedulable": int(live.get("pending") or 0) == 0,
        "allow_redispatch_inflight": False,
        "cache_age_s": 0.0,
        "last_verified_at": time.strftime("%Y-%m-%d %H:%M:%S CST", time.localtime(now)),
        "error": "",
        "live": live,
    }


def get_l40s_status(max_age_s: float = 75.0, force_refresh: bool = False) -> dict:
    now = time.time()
    if not force_refresh and CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if now - float(cached.get("ts", 0)) <= max_age_s and cached.get("jobs"):
                cached["from_cache"] = True
                return cached
        except Exception:
            pass

    # Acquire brief lock so concurrent callers share a single SSH query
    got_lock = False
    for _ in range(20):
        try:
            fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            got_lock = True
            break
        except FileExistsError:
            try:
                if time.time() - LOCK_FILE.stat().st_mtime > 35:
                    LOCK_FILE.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.4)
            if CACHE_FILE.exists():
                try:
                    cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                    if time.time() - float(cached.get("ts", 0)) <= max_age_s:
                        cached["from_cache"] = True
                        return cached
                except Exception:
                    pass

    try:
        raw = _exec_l40s(
            "/opt/conda/bin/python /workspace/auto_queue/gpu_queue_runner.py --work_dir /workspace/auto_queue status | tail -n 25"
        )
        jobs = []
        for line in raw.splitlines():
            m = QUEUE_LINE_RE.match(line)
            if m:
                jobs.append({
                    "state": m.group(1).strip().lower(),
                    "priority": m.group(2).strip(),
                    "job_id": m.group(3).strip(),
                    "elapsed": m.group(4).strip(),
                    "desc": m.group(5).strip(),
                })
        if not jobs and "(queue empty)" not in raw:  # a real empty queue is a state, not an error
            raise RuntimeError(f"Empty L40S queue output (refusing to overwrite cache): {raw.strip()[:140]}")
        data = {
            "ts": time.time(),
            "updated_iso": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "from_cache": False,
            "jobs": jobs,
            "raw_tail": "\n".join(raw.strip().splitlines()[-12:]),
        }
        _atomic_write_json(CACHE_FILE, data)
        return data
    finally:
        if got_lock:
            try:
                LOCK_FILE.unlink(missing_ok=True)
            except OSError:
                pass


L40S_STATUS_CMD = "/opt/conda/bin/python /workspace/auto_queue/gpu_queue_runner.py --work_dir /workspace/auto_queue status"


def l40s_live_counts() -> dict | None:
    """Fresh, untruncated read of the l40s-1 queue, plus whether its recorded daemon PID is a live gpu_queue_runner
    daemon (queue_state.json keeps the PID after the daemon exits). None when the queue cannot be read. Routing and the
    patrol's L40S_IDLE use this, never the 75 s cached `status | tail -n 25` view: active jobs listed above 25 finished
    ones were cut off there, and back-to-back callers all saw the same stale snapshot."""
    probe = (f'out=$({L40S_STATUS_CMD}); printf "%s\\n" "$out"; '
             'pid=$(printf "%s\\n" "$out" | sed -n "s/^Daemon PID: \\([0-9][0-9]*\\).*/\\1/p" | head -n 1); '
             '{ [ -n "$pid" ] && tr "\\0" " " < "/proc/$pid/cmdline" 2>/dev/null | grep -q "gpu_queue_runner.* daemon" '
             '&& echo L40S_DAEMON_ALIVE; } || true')
    try:
        raw = _exec_l40s(probe)
    except Exception:
        return None
    pid = re.search(r"^Daemon PID: (\S+)", raw, re.M)
    if not pid:
        return None
    states = [m.group(1).lower() for line in raw.splitlines() if (m := QUEUE_LINE_RE.match(line))]
    return {"running": states.count("running"), "pending": states.count("pending"),
            "daemon_alive": "L40S_DAEMON_ALIVE" in raw, "daemon_pid": pid.group(1)}


def _extract_max_slot_num(jobs: list[dict]) -> int:
    max_n = 0
    for j in jobs:
        for txt in (str(j.get("priority") or ""), str(j.get("job_id") or "")):
            m = re.match(r"^[pP](\d+)\b|^[pP](\d+)_", txt.strip())
            if m:
                val = int(m.group(1) or m.group(2))
                if val > max_n:
                    max_n = val
    return max_n


def alloc_l40s_slot(slug: str) -> dict:
    """原子分配唯一递增的 L40S 队列槽位号 P<N> 与 job_id，彻底杜绝多窗口并发手猜撞号（如双 P138）。"""
    clean = re.sub(r"^[pP]\d+[_-]+", "", (slug or "job").strip())
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", clean).strip("_").lower() or "job"

    got_lock = False
    for _ in range(30):
        try:
            fd = os.open(str(SLOT_LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            got_lock = True
            break
        except FileExistsError:
            try:
                if time.time() - SLOT_LOCK_FILE.stat().st_mtime > 15:
                    SLOT_LOCK_FILE.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.2)

    try:
        remote_max = 0
        try:
            snap = get_l40s_status(max_age_s=20.0)
            remote_max = _extract_max_slot_num(snap.get("jobs", []))
        except Exception:
            if CACHE_FILE.exists():
                try:
                    cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                    remote_max = _extract_max_slot_num(cached.get("jobs", []))
                except Exception:
                    pass

        local_max = 0
        if SLOT_WATERMARK_FILE.is_file():
            try:
                local_max = int(SLOT_WATERMARK_FILE.read_text(encoding="utf-8").strip())
            except Exception:
                local_max = 0

        next_n = max(remote_max, local_max) + 1
        tmp_w = SLOT_WATERMARK_FILE.with_name(f".l40s_last_slot.tmp.{os.getpid()}")
        tmp_w.write_text(f"{next_n}\n", encoding="utf-8")
        os.replace(tmp_w, SLOT_WATERMARK_FILE)
        return {
            "slot": f"P{next_n}",
            "priority": next_n,
            "job_id": f"p{next_n}_{clean}",
            "previous_max": max(remote_max, local_max),
        }
    finally:
        if got_lock:
            try:
                SLOT_LOCK_FILE.unlink(missing_ok=True)
            except OSError:
                pass


def wait_l40s_job(target: str, interval_s: int, max_wait_s: int) -> int:
    t0 = time.monotonic()
    needle = target.strip().lower()
    ever_seen = False
    miss_streak = 0
    while time.monotonic() - t0 < max_wait_s:
        try:
            snap = get_l40s_status(max_age_s=min(45.0, interval_s * 0.6))
            jobs = snap.get("jobs", [])
            exact = [j for j in jobs if j["job_id"].lower() == needle]
            by_id = exact if exact else [j for j in jobs if needle in j["job_id"].lower()]
            matched = by_id if by_id else [j for j in jobs if needle == j["priority"].lower()]
            if matched:
                ever_seen = True
                miss_streak = 0
                # 若同优先级曾撞号匹配多条，须全部退出 pending/running 才视为完赛，防提前误唤醒
                if all(m["state"] not in ("pending", "running") for m in matched):
                    latest = matched[-1]
                    print(
                        f"L40S_JOB_FINISHED job={latest['job_id']} priority={latest['priority']} "
                        f"state={latest['state']} elapsed={latest['elapsed']}"
                    )
                    if latest["state"] in ("failed", "cancelled", "killed", "error", "interrupted"):
                        return 4
                    return 0
            elif len(jobs) >= 3 and not ever_seen:
                miss_streak += 1
                if miss_streak >= 2:
                    print(f"L40S_JOB_NOT_FOUND target={target} (check exact job_id in status)", file=sys.stderr)
                    return 2
        except Exception as exc:
            sys.stderr.write(f"[warn] poll transient error: {exc}\n")
        time.sleep(interval_s)

    print(f"L40S_WAIT_TIMEOUT target={target} after {max_wait_s}s", file=sys.stderr)
    return 3


def wait_ssh_job(host: str, pid: int | None, remote_json: str | None, remote_log: str | None,
                 interval_s: int, max_wait_s: int) -> int:
    if not pid and not remote_json:
        print("ERROR: --ssh-host 模式下必须至少提供 --pid 或 --remote-json", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    checks = []
    if remote_json:
        checks.append(f"(test -s {remote_json} && echo JSON_READY=1 || echo JSON_READY=0)")
    if pid:
        checks.append(f"(kill -0 {pid} 2>/dev/null && echo PID_ALIVE=1 || echo PID_ALIVE=0)")
    probe_cmd = " ; ".join(checks)

    while time.monotonic() - t0 < max_wait_s:
        try:
            r = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                    "-o", "ServerAliveInterval=4", "-o", "ServerAliveCountMax=1",
                    host, probe_cmd,
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12,
            )
            if r.returncode == 0:
                out = r.stdout
                json_ready = "JSON_READY=1" in out
                pid_dead = (pid is not None) and ("PID_ALIVE=0" in out)
                if json_ready or pid_dead:
                    tail_txt = ""
                    if remote_log:
                        tr = subprocess.run(
                            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, f"tail -n 15 {remote_log} 2>/dev/null"],
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                        )
                        tail_txt = tr.stdout.strip()
                    print(f"SSH_JOB_FINISHED host={host} json_ready={json_ready} pid_exited={pid_dead}")
                    if tail_txt:
                        print(tail_txt)
                    return 0
        except Exception as exc:
            sys.stderr.write(f"[warn] ssh poll error ({host}): {exc}\n")
        time.sleep(interval_s)

    print(f"SSH_WAIT_TIMEOUT host={host} after {max_wait_s}s", file=sys.stderr)
    return 3


def _colab_safe_probe(probe_py: str, timeout_s: int = 45) -> tuple[bool, str]:
    """在 Colab Cell 0 空闲时执行轻量探测/拉回（若 Cell 0 正在前台运行任务则绝不覆盖代码）。"""
    try:
        if __package__:
            from . import colab_exec
        else:
            import colab_exec
        rc, out = colab_exec._run_code_in_cell0(probe_py, timeout_s=timeout_s, poll_s=1.5)
        return (rc == 0), out
    except (RuntimeError, OSError, ImportError) as exc:
        return False, str(exc)


def _write_colab_active_marker(payload: dict) -> None:
    try:
        COLAB_ACTIVE_JOB_FILE.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(COLAB_ACTIVE_JOB_FILE, payload)
    except Exception:
        pass


def _clear_colab_active_marker(reason: str = "finished") -> None:
    try:
        if COLAB_ACTIVE_JOB_FILE.is_file():
            cur = json.loads(COLAB_ACTIVE_JOB_FILE.read_text(encoding="utf-8"))
            if isinstance(cur, dict) and cur.get("watcher_pid") not in (None, os.getpid()):
                return
            cur["active"] = False
            cur["ended_reason"] = reason
            cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _atomic_write_json(COLAB_ACTIVE_JOB_FILE, cur)
    except Exception:
        pass


def wait_colab_job(
    pid: int | None,
    remote_json: str | None,
    remote_log: str | None,
    local_json: str | None,
    local_log: str | None,
    interval_s: int,
    backup_every_s: int,
    max_wait_s: int,
    log_tail_bytes: int = 0,
) -> int:
    """零 LLM Token 监听 Colab start_new_session 后台作业：定期静默备份日志/结果，完赛单次退出唤醒 Agent。"""
    if not pid and not remote_json:
        print("ERROR: --colab-wait 模式下必须至少提供 --pid 或 --remote-json", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    last_backup = 0.0
    started_iso = time.strftime("%Y-%m-%d %H:%M:%S")
    _write_colab_active_marker({
        "active": True,
        "watcher_pid": os.getpid(),
        "remote_pid": pid,
        "remote_log": remote_log or "",
        "remote_json": remote_json or "",
        "local_json": local_json or "",
        "local_log": local_log or "",
        "started_at": started_iso,
        "updated_at": started_iso,
        "remote_alive": True,
    })

    try:
        while time.monotonic() - t0 < max_wait_s:
            now_m = time.monotonic()
            do_full_pull = (now_m - last_backup >= backup_every_s)
            probe_script = f"""
import base64, json, os, pathlib
pid = {pid!r}
r_json = {remote_json!r}
r_log = {remote_log!r}
do_pull = {do_full_pull!r}

alive = False
if pid is not None:
    try:
        os.kill(int(pid), 0)
        # Exclude zombie processes
        stat_p = pathlib.Path(f"/proc/{{int(pid)}}/status")
        if stat_p.exists() and "State:\\tZ" in stat_p.read_text(errors="ignore"):
            alive = False
        else:
            alive = True
    except OSError:
        alive = False

j_exists = bool(r_json and pathlib.Path(r_json).is_file() and pathlib.Path(r_json).stat().st_size > 2)
finished = (not alive) if pid is not None else j_exists

res = {{"alive": alive, "json_ready": j_exists, "finished": finished, "log_tail": "", "log_b64": "", "json_b64": ""}}
if r_log and pathlib.Path(r_log).is_file():
    with pathlib.Path(r_log).open("rb") as log_file:
        if {log_tail_bytes!r}:
            log_file.seek(max(0, os.fstat(log_file.fileno()).st_size - {log_tail_bytes!r}))
        raw_log = log_file.read()
    res["log_tail"] = raw_log[-2500:].decode("utf-8", errors="replace")
    if (do_pull or finished) and {bool(local_log)!r}:
        res["log_b64"] = base64.b64encode(raw_log).decode("ascii")
if j_exists and (do_pull or finished) and {bool(local_json)!r}:
    res["json_b64"] = base64.b64encode(pathlib.Path(r_json).read_bytes()).decode("ascii")
print("__COLAB_PROBE__" + json.dumps(res, ensure_ascii=False))
""".strip()

            try:
                ok, out = _colab_safe_probe(probe_script, timeout_s=60)
                if ok and "__COLAB_PROBE__" in out:
                    payload_str = out.split("__COLAB_PROBE__", 1)[1].strip().splitlines()[0]
                    info = json.loads(payload_str)
                    _write_colab_active_marker({
                        "active": not bool(info.get("finished")),
                        "watcher_pid": os.getpid(),
                        "remote_pid": pid,
                        "remote_log": remote_log or "",
                        "remote_json": remote_json or "",
                        "local_json": local_json or "",
                        "local_log": local_log or "",
                        "started_at": started_iso,
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "remote_alive": bool(info.get("alive")),
                    })
                    if info.get("log_b64") and local_log:
                        lp = Path(local_log)
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        lp.write_bytes(base64.b64decode(info["log_b64"]))
                        last_backup = now_m
                    if info.get("json_b64") and local_json:
                        jp = Path(local_json)
                        jp.parent.mkdir(parents=True, exist_ok=True)
                        tmp_jp = jp.with_name(f"{jp.name}.tmp.{os.getpid()}")
                        tmp_jp.write_bytes(base64.b64decode(info["json_b64"]))
                        os.replace(tmp_jp, jp)
                        last_backup = now_m
                    if do_full_pull:
                        last_backup = now_m
                    if info.get("finished"):
                        _clear_colab_active_marker("finished")
                        print(
                            f"COLAB_JOB_FINISHED pid={pid} json_ready={info.get('json_ready')} "
                            f"pid_exited={not info.get('alive')} local_json={local_json or '-'}"
                        )
                        if info.get("log_tail"):
                            print("\n".join(info["log_tail"].strip().splitlines()[-15:]))
                        return 0
                else:
                    sys.stderr.write(f"[warn] colab probe skipped/transient: {out[:120]}\n")
            except Exception as exc:
                sys.stderr.write(f"[warn] colab poll error: {exc}\n")

            time.sleep(interval_s)

        _clear_colab_active_marker("timeout")
        print(f"COLAB_WAIT_TIMEOUT pid={pid} after {max_wait_s}s", file=sys.stderr)
        return 3
    finally:
        _clear_colab_active_marker("exited")


DEFAULT_NV_LANES = [
    ("NV1", "nv1", "611b2586-c83a-4483-95cd-1710e19a0f4e"),
    ("NV2", "nv2", "64578310-8c77-48e0-8e41-49212c2c6bc0"),
    ("NV3", "nv3", "d0075014-4078-459a-8f78-a45e70e4babe"),
    ("NV4", "nv4", "88c2fe4b-a781-4e6c-9fcc-c5af400ac9b5"),
    ("NV5", "nv5", "4f078477-ceca-4bde-97e5-7bca2e753dd8"),
]
NV_LANES_FILE = STATE_DIR / "nv_lanes.json"
REVIEW_QUEUE_FILE = STATE_DIR / "review_queue.json"


def _scan_undelivered_for_cid(brain_dir: Path, cid: str, now: float) -> dict:
    """扫描指定会话 brain/<cid>/.system_generated/messages/undelivered/ 积压未投递消息（精准识别重启后 unloaded 掉线窗口）。"""
    if not cid or not re.match(r"^[0-9a-fA-F-]{32,40}$", cid):
        return {"count": 0, "oldest_min": 0.0, "conv_idle_min": 0.0, "items": []}
    cdir = brain_dir / cid
    tp = cdir / ".system_generated" / "logs" / "transcript.jsonl"
    conv_idle = (now - tp.stat().st_mtime) / 60.0 if tp.is_file() else -1.0
    udir = cdir / ".system_generated" / "messages" / "undelivered"
    if not udir.is_dir():
        return {"count": 0, "oldest_min": 0.0, "conv_idle_min": conv_idle, "items": []}
    ufiles = sorted(udir.glob("*"), key=lambda p: p.stat().st_mtime)
    if not ufiles:
        return {"count": 0, "oldest_min": 0.0, "conv_idle_min": conv_idle, "items": []}
    oldest_min = max(0.0, (now - ufiles[0].stat().st_mtime) / 60.0)
    items = []
    mdir = cdir / ".system_generated" / "messages"
    for uf in ufiles:
        mf = mdir / f"{uf.name}.json"
        sender, ts, body = "unknown", "", ""
        if mf.is_file():
            try:
                d = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
                sender = str(d.get("sender") or "unknown")
                ts = str(d.get("timestamp") or d.get("created_at") or "")
                body = str(d.get("content") or d.get("message") or "")
            except Exception:
                pass
        items.append({
            "msg_id": uf.name,
            "age_min": round(max(0.0, (now - uf.stat().st_mtime) / 60.0), 1),
            "sender": sender,
            "timestamp": ts,
            "preview": body.replace("\n", " ")[:140],
            "body": body,
        })
    return {"count": len(items), "oldest_min": round(oldest_min, 1), "conv_idle_min": round(conv_idle, 1), "items": items}


@contextmanager
def _state_lock(path):
    """OS lock covers read, version check, snapshot and replace. Released on crash."""
    with path.with_suffix(".lock").open("a+b") as fp:
        if os.name == "nt":
            import msvcrt
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        yield


def _read_reviews(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("invalid review queue")
    seen = set()
    for rec in data["items"]:
        if not isinstance(rec, dict) or rec.get("status") not in ("PENDING", "RESOLVED", "SUPERSEDED"):
            raise ValueError("invalid review row")
        key = (rec.get("idea_id"), rec.get("role"), rec.setdefault("version", "legacy"))
        if not all(isinstance(x, str) and x for x in key) or key in seen:
            raise ValueError("duplicate or invalid review key")
        seen.add(key)
        if rec["status"] != "RESOLVED":
            rec["verdict"] = ""
    return data


class ResolveRefused(Exception):
    """Raised by a before_resolve hook to leave the ticket untouched (returns rc 5)."""


def _resolve_lane_for_cid(cid: str) -> str:
    """Resolve a unique lane name from nv_lanes.json for a given cid (returns '' if ambiguous or missing)."""
    cid_c = (cid or "").strip()
    if not cid_c:
        return ""
    matches = [x.get("name", "") for x in load_lane_records() if x.get("cid") == cid_c and x.get("name")]
    uniq = sorted(set(matches))
    return uniq[0] if len(uniq) == 1 else ""


def _review_outbox_path() -> Path:
    return STATE_DIR / "review_outbox.json"


def _load_review_outbox() -> dict:
    p = _review_outbox_path()
    if not p.is_file():
        return {"items": {}}
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) and isinstance(d.get("items"), dict) else {"items": {}}
    except (OSError, ValueError):
        return {"items": {}}


def flush_review_outbox(*, qdir: Path | None = None) -> dict:
    """P0-05: idempotently deliver persisted review verdict notifications, routing retired addresses to monitor."""
    q = (qdir or STATE_DIR).resolve()
    outbox_p = q / "review_outbox.json"
    sent: list[str] = []
    errors: list[str] = []
    with _state_lock(outbox_p):
        try:
            d = json.loads(outbox_p.read_text(encoding="utf-8-sig")) if outbox_p.is_file() else {"items": {}}
        except (OSError, ValueError):
            d = {"items": {}}
        items = d.setdefault("items", {})
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ar_mail  # noqa: PLC0415
        for key, item in list(items.items()):
            if item.get("status") == "SENT":
                continue
            target = item.get("reply_to") or item.get("sender_lane") or "monitor"
            try:
                mid = ar_mail.send(
                    item["role"], target, item["subject"], item["body"],
                    refs=[item["ref"]] if item.get("ref") else [], push=False, qdir=q,
                )
                item.update(status="SENT", delivered_to=target, mail_id=mid,
                            sent_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                sent.append(key)
            except ValueError:
                # Retired or unknown lane -> route to monitor so verdict is never lost
                try:
                    mid = ar_mail.send(
                        item["role"], "monitor", f"{item['subject']}（原收件 {target} 已退役/不可达）",
                        item["body"], refs=[item["ref"]] if item.get("ref") else [], push=False, qdir=q,
                    )
                    item.update(status="SENT", delivered_to="monitor", mail_id=mid,
                                sent_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    sent.append(key)
                except Exception as exc:  # noqa: BLE001
                    item["last_error"] = str(exc)[:200]
                    errors.append(f"{key}: {exc}")
            except Exception as exc:  # noqa: BLE001
                item["last_error"] = str(exc)[:200]
                errors.append(f"{key}: {exc}")
        _atomic_write_json(outbox_p, d)
    return {"sent": sent, "errors": errors}


def manage_review_queue(action, idea_id="", role="auditor", sender_cid="", exp_dir="",
                        verdict="", note="", show_all=False, version="", before_resolve=None,
                        sender_lane="", resolver_cid="", notify=False):
    """Version is immutable. Redelivery of the same item is idempotent.

    P0-05: persists stable sender_lane/reply_to, enforces active role/generation and anti-self-sign checks under lock,
    and atomically persists verdict notification into review_outbox.json for idempotent delivery.
    """
    path = REVIEW_QUEUE_FILE
    backup = path.with_suffix(".backup.json")
    role, iid, version = role.strip().lower(), idea_id.strip().upper(), version.strip()
    if action not in ("list", "restore", "enqueue", "resolve"):
        return 2
    if action in ("enqueue", "resolve"):
        if not iid or role not in ("auditor", "controller") or not version or version == "legacy":
            print("review requires id, auditor/controller and --evidence-version", file=sys.stderr)
            return 2
        if action == "resolve" and not verdict.strip():
            return 2
    try:
        with _state_lock(path):
            if action == "restore":
                restored = _read_reviews(backup)
                if path.exists():
                    try:
                        _read_reviews(path)
                    except ValueError:
                        damaged = path.with_suffix(f".corrupt.{time.time_ns()}.json")
                        damaged.write_bytes(path.read_bytes())
                    else:
                        return 2  # Never roll a healthy queue back.
                _atomic_write_json(path, restored)
                return 0
            data = _read_reviews(path) if path.exists() or backup.exists() else {"items": []}
            items = data["items"]
            if action == "list":
                for x in items:
                    if (show_all or x["status"] == "PENDING") and role in ("all", x["role"]):
                        print(f"[{x['status']}] {x['role']} {x['idea_id']}@{x['version']} "
                              f"verdict={x.get('verdict') or '-'} lane={x.get('sender_lane') or '-'} "
                              f"reply_to={x.get('reply_to') or '-'} sender={x.get('sender_cid', '')} "
                              f"dir={x.get('exp_dir', '')} {x.get('note', '')[:90]}")
                return 0
            same = [x for x in items if x["idea_id"] == iid and x["role"] == role]
            rec = next((x for x in same if x["version"] == version), None)
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if rec and rec["status"] == "SUPERSEDED":
                print("STALE_REVIEW", iid, role, version, file=sys.stderr)
                return 3
            if action == "enqueue":
                if rec:
                    print("ALREADY_" + rec["status"], iid, role, version)
                    return 0
                for old in same:
                    old["prior_verdict"] = old.get("verdict", "")
                    old.update(status="SUPERSEDED", verdict="")
                lane_res = (sender_lane or "").strip() or _resolve_lane_for_cid(sender_cid)
                reply_to = lane_res or "monitor"
                rec = dict(idea_id=iid, role=role, version=version, status="PENDING",
                           sender_cid=sender_cid, sender_lane=lane_res, reply_to=reply_to,
                           exp_dir=exp_dir, submitted_at=now, updated_at=now, verdict="", note=note)
                items.append(rec)
            else:
                if not rec:
                    return 3
                v_clean = verdict.strip()
                if rec["status"] == "RESOLVED":
                    return 0 if rec.get("verdict") == v_clean else 3
                # P0-05: verify active role owner, generation, non-self-sign, and controller PASS checks.json under lock
                eff_resolver = (resolver_cid or "").strip()
                cur_owner = _id_text(STATE_DIR / ROLE_ID_FILES[role]) if role in ROLE_ID_FILES else ""
                if eff_resolver:
                    if cur_owner and eff_resolver != cur_owner:
                        print(f"RESOLVE_REFUSED {iid} {role} {version}: stale reviewer cid={eff_resolver} != active={cur_owner}",
                              file=sys.stderr)
                        return 5
                    if rec.get("sender_cid") and eff_resolver == rec.get("sender_cid"):
                        print(f"RESOLVE_REFUSED {iid} {role} {version}: submitter cannot self-approve ({eff_resolver})",
                              file=sys.stderr)
                        return 5
                    if rec.get("sender_lane"):
                        lane_cids = {x.get("cid") for x in load_lane_records() if x.get("name") == rec.get("sender_lane")}
                        if eff_resolver in lane_cids:
                            print(f"RESOLVE_REFUSED {iid} {role} {version}: lane owner cannot self-approve", file=sys.stderr)
                            return 5
                    if role == "controller" and v_clean.upper() == "PASS" and rec.get("exp_dir"):
                        cp = Path(rec["exp_dir"]) / "checks.json"
                        if not cp.is_file():
                            print(f"RESOLVE_REFUSED {iid} {role} {version}: controller PASS requires checks.json", file=sys.stderr)
                            return 5
                        try:
                            ch = json.loads(cp.read_text(encoding="utf-8-sig"))
                        except (OSError, ValueError) as exc:
                            print(f"RESOLVE_REFUSED {iid} {role} {version}: unreadable checks.json ({exc})", file=sys.stderr)
                            return 5
                        if ch.get("evidence_version") != version or ch.get("reviewer") != eff_resolver:
                            print(f"RESOLVE_REFUSED {iid} {role} {version}: checks.json version/reviewer mismatch", file=sys.stderr)
                            return 5
                        if not all(ch.get(k) is True for k in ("independent", "fair", "replayed", "novel", "holdout")):
                            print(f"RESOLVE_REFUSED {iid} {role} {version}: checks.json 5 boolean gates not all true", file=sys.stderr)
                            return 5
                if before_resolve is not None:
                    try:
                        before_resolve(rec)  # under the queue lock: the ticket is still this PENDING version
                    except ResolveRefused as exc:
                        print(f"RESOLVE_REFUSED {iid} {role} {version}: {exc}", file=sys.stderr)
                        return 5
                # Record binding generation for auditability
                gen = 0
                try:
                    bdata = json.loads(_bindings_file().read_text(encoding="utf-8-sig"))
                    gen = int((bdata.get(role) or {}).get("generation") or 0)
                except (OSError, ValueError, TypeError):
                    pass
                is_verified = bool(eff_resolver and cur_owner and eff_resolver == cur_owner)
                rec.update(status="RESOLVED", verdict=v_clean, updated_at=now,
                           resolved_by=eff_resolver,
                           resolver_cid=eff_resolver,
                           resolver_verified=is_verified,
                           resolved_generation=gen,
                           note=note or rec.get("note", ""))
                # Persist idempotent outbox notification atomically before releasing lock
                outbox_p = _review_outbox_path()
                ob = _load_review_outbox()
                tkey = _ticket_key(rec)
                if tkey not in ob["items"]:
                    r_lane = rec.get("sender_lane") or _resolve_lane_for_cid(rec.get("sender_cid", ""))
                    r_to = rec.get("reply_to") or r_lane or "monitor"
                    ob["items"][tkey] = {
                        "ticket_key": tkey,
                        "idea_id": iid,
                        "role": role,
                        "version": version,
                        "verdict": v_clean,
                        "sender_lane": r_lane,
                        "reply_to": r_to,
                        "subject": f"{'初审' if role == 'auditor' else '总控'} {iid} {v_clean}",
                        "body": f"裁决: {v_clean}\n版本: {version}\n理由: {note or rec.get('note', '')}",
                        "ref": rec.get("exp_dir", ""),
                        "status": "PENDING_SEND",
                        "created_at": now,
                    }
                    _atomic_write_json(outbox_p, ob)
            data["updated_at"] = now
            _atomic_write_json(path, data)
            _atomic_write_json(backup, data)
            print(rec["status"], iid, role, version, rec["verdict"] or "-")
        if action == "resolve" and notify:
            flush_review_outbox(qdir=STATE_DIR)
        return 0
    except (OSError, ValueError) as exc:
        print(f"REVIEW_QUEUE_BLOCKED {exc} (preserved, verify backup before --restore-reviews)",
              file=sys.stderr)
        return 4


def _ticket_key(rec) -> str:
    return f"{rec['idea_id']}|{rec['role']}|{rec['version']}"


def pending_reviews(role: str, *, now: float | None = None) -> list:
    """This role's PENDING tickets not handed out yet (or whose retry cool-down has passed). Read-only."""
    if not REVIEW_QUEUE_FILE.exists() and REVIEW_QUEUE_FILE.with_suffix(".backup.json").exists():
        raise ValueError("review queue missing but backup exists: verify and --restore-reviews")
    data = _read_reviews(REVIEW_QUEUE_FILE) if REVIEW_QUEUE_FILE.exists() else {"items": []}
    seen_p = STATE_DIR / f"seen_reviews_{role}.json"
    try:
        seen = json.loads(seen_p.read_text(encoding="utf-8")) if seen_p.is_file() else {}
    except (OSError, ValueError):
        seen = {}
    now = time.time() if now is None else now
    out = []
    for rec in data["items"]:
        if rec["status"] != "PENDING" or rec["role"] != role:
            continue
        mark = seen.get(_ticket_key(rec), 0)
        if float(mark.get("next", 0) if isinstance(mark, dict) else mark) > now:
            continue
        s_lane = rec.get("sender_lane") or _resolve_lane_for_cid(rec.get("sender_cid", ""))
        r_to = rec.get("reply_to") or s_lane or "monitor"
        out.append(dict(idea_id=rec["idea_id"], role=rec["role"], evidence_version=rec["version"],
                        evidence_path=str(Path(rec.get("exp_dir") or ".") / (rec.get("note") or "evidence.json")),
                        state_dir=rec.get("exp_dir", ""), submitted_at=rec.get("submitted_at", ""),
                        sender_cid=rec.get("sender_cid", ""), sender_lane=s_lane, reply_to=r_to))
    return out


def mark_review_seen(rec: dict, retry_after: float, error: str = "") -> int:
    """Hand-out record for one ticket (written by the hub host, never by the read-only wait):
    not offered again before retry_after (epoch seconds). Returns the attempt count so far."""
    seen_p = STATE_DIR / f"seen_reviews_{rec['role']}.json"
    with _state_lock(seen_p):
        try:
            seen = json.loads(seen_p.read_text(encoding="utf-8")) if seen_p.is_file() else {}
        except (OSError, ValueError):
            seen = {}
        key = f"{rec['idea_id']}|{rec['role']}|{rec['evidence_version']}"
        old = seen.get(key) if isinstance(seen.get(key), dict) else {}
        attempts = int(old.get("attempts", 0)) + (1 if error else 0)
        seen[key] = {"next": retry_after, "attempts": attempts, "error": error[:300]}
        _atomic_write_json(seen_p, seen)
        return attempts


ROLE_ID_FILES = {"auditor": "early_auditor_id.txt", "controller": "lead_controller_id.txt", "monitor": "repo_manager_id.txt"}


def _bindings_file() -> Path:
    return STATE_DIR / "role_bindings.json"  # resolved at call time: follows a redirected STATE_DIR


def _id_text(path: Path) -> str:
    """'' only when the file is absent. Windows: a reader can meet the writer's os.replace, so PermissionError is
    retried; any other read failure raises instead of passing for 'nobody registered'."""
    for n in range(6):
        try:
            return path.read_text(encoding="utf-8-sig").strip()
        except FileNotFoundError:
            return ""
        except PermissionError:
            if n == 5:
                raise
            time.sleep(0.05 * (n + 1))
    return ""


def role_runtime(role: str) -> str:
    """Runtime of the conversation the role's id file names: `codex` when a GPT review service owns it, the runtime
    given to --bind-role otherwise, `unknown` when nobody recorded it (e.g. an id file written by hand)."""
    cur = _id_text(STATE_DIR / ROLE_ID_FILES[role])
    if not cur:
        return ""
    try:
        rec = json.loads(_bindings_file().read_text(encoding="utf-8-sig")).get(role) or {}
        if rec.get("cid") == cur:
            return str(rec.get("runtime") or "unknown")
    except (OSError, ValueError, AttributeError):
        pass
    return "unknown"


_HANDOVER_STRUCT_RE = re.compile(
    r"^handover-(?P<owner>[A-Za-z0-9][A-Za-z0-9._-]{0,47})-"
    r"(?P<date>\d{4}-\d{2}-\d{2})-"
    r"(?P<cid_prefix>[A-Za-z0-9_-]{6,16})-"
    r"(?P<attempt>[0-9a-fA-F]{8})\.md$"
)
_MANAGER_ID_FILE_RE = re.compile(r"^idea_manager_([A-Za-z0-9][A-Za-z0-9_-]{0,40})_id\.txt$")


def _resolve_bindable_role(role: str) -> tuple[str, str] | None:
    """Resolve any lock-bound non-lane role to (canonical_role, id_filename)."""
    r = (role or "").strip().lower()
    if not r:
        return None
    if r in ROLE_ID_FILES:
        return r, ROLE_ID_FILES[r]
    if r in ("upgrade", "pipeline_optimizer"):
        return "upgrade", "pipeline_optimizer_id.txt"
    if r == "idea-manager":
        return "idea-manager", "idea_manager_id.txt"
    m_im = re.fullmatch(r"im-([a-z0-9][a-z0-9_-]{0,36})", r)
    if m_im:
        slug_raw = m_im.group(1)
        return f"im-{slug_raw.replace('_', '-')}", f"idea_manager_im_{slug_raw.replace('-', '_')}_id.txt"
    m_mgr = re.fullmatch(r"idea-manager-([a-z0-9][a-z0-9_-]{0,36})", r)
    if m_mgr:
        tag_raw = m_mgr.group(1)
        tag_us = tag_raw.replace("-", "_")
        if tag_us == "im" or tag_us.startswith("im_"):
            return None
        return f"idea-manager-{tag_raw.replace('_', '-')}", f"idea_manager_{tag_us}_id.txt"
    return None


def _manager_alias_files(role_canon: str) -> list[Path]:
    """All idea_manager_*_id.txt files in STATE_DIR normalizing to role_canon (sorted, matching ar_mail.manager_id_map).
    Uses os.scandir() directly so enumeration OSError (e.g. PermissionError) propagates instead of silently returning []."""
    entries: list[tuple[str, Path]] = []
    try:
        it = os.scandir(STATE_DIR)
    except FileNotFoundError:
        return []
    with it:
        for entry in it:
            if not entry.is_file():
                continue
            m = _MANAGER_ID_FILE_RE.match(entry.name)
            if not m:
                continue
            tag = m.group(1).lower().replace("_", "-")
            addr = tag if tag.startswith("im-") else f"idea-manager-{tag}"
            if addr == role_canon:
                entries.append((entry.name, Path(entry.path)))
    entries.sort(key=lambda kv: kv[0])
    return [p for _, p in entries]


def _role_effective_id(role_canon: str, id_fname: str) -> tuple[str, list[Path], list[str]]:
    """Resolve effective CID for role_canon, honoring legacy hyphen/underscore manager alias files identically to ar_mail.
    Raises OSError / UnicodeDecodeError if any target role ID file cannot be read (caller MUST block with rc=4)."""
    canonical = STATE_DIR / id_fname
    if role_canon in ROLE_ID_FILES or role_canon in ("upgrade", "idea-manager"):
        cur = _id_text(canonical)
        return cur, [canonical], ([cur] if cur else [])
    files = _manager_alias_files(role_canon)
    if canonical.is_file() and canonical not in files:
        files.append(canonical)
    effective = ""
    distinct: list[str] = []
    for fp in files:
        c = _id_text(fp)
        if c:
            effective = c
            if c not in distinct:
                distinct.append(c)
    return effective, files, distinct


def _all_bound_role_cids() -> dict[str, str]:
    """Current non-empty CIDs across all fixed and dynamic non-lane roles (tolerating corrupt unrelated files)."""
    out: dict[str, str] = {}
    for role_name, fname in (
        ("auditor", "early_auditor_id.txt"),
        ("controller", "lead_controller_id.txt"),
        ("monitor", "repo_manager_id.txt"),
        ("upgrade", "pipeline_optimizer_id.txt"),
        ("idea-manager", "idea_manager_id.txt"),
    ):
        try:
            c = _id_text(STATE_DIR / fname)
        except (OSError, UnicodeDecodeError):
            continue
        if c:
            out[role_name] = c
    for mgr_name, mgr_cid in _manager_id_map().items():
        if mgr_cid:
            out[mgr_name] = mgr_cid
    return out


def _resolve_handover_path(handover_file: str, owner_tag: str = "") -> Path | None:
    raw = (handover_file or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = STATE_DIR / p
    try:
        if p.is_symlink():
            return None
        res = p.resolve()
        state_root = STATE_DIR.resolve()
    except OSError:
        return None
    if res.parent != state_root:
        return None
    m = _HANDOVER_STRUCT_RE.fullmatch(res.name)
    if not m:
        return None
    tag_clean = owner_tag.strip().lower()
    if tag_clean and m.group("owner").lower() != tag_clean:
        return None
    return res


def bind_role(role: str, cid: str, runtime: str = "antigravity", replace: str = "", handover_file: str = "") -> int:
    """Register a conversation of any runtime as auditor, controller, monitor, upgrade, idea-manager or im-<slug>.
    A GPT review service whose thread is no longer named by the id file reports REPLACED and stops reviewing."""
    cid, runtime = cid.strip(), (runtime.strip().lower() or "antigravity")
    if not re.match(r"^[a-z][a-z0-9_-]{0,31}$", runtime):
        print(f"--runtime must be a short name such as antigravity or codex, got {runtime!r}", file=sys.stderr)
        return 2
    resolved = _resolve_bindable_role(role)
    if resolved is None or not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", cid):
        print(
            "--bind-role needs auditor|controller|monitor|upgrade|idea-manager|im-<slug>|idea-manager-<tag> "
            "and --cid <conversation id>",
            file=sys.stderr,
        )
        return 2
    role_canon, id_fname = resolved
    idf = STATE_DIR / id_fname
    bfile = _bindings_file()
    with _state_lock(bfile), _state_lock(NV_LANES_FILE):
        if handover_file.strip():
            hf = _resolve_handover_path(handover_file, owner_tag=role_canon)
            aborted = hf.with_name(hf.name + ".aborted") if hf is not None else None
            if hf is None or not hf.is_file() or (aborted is not None and aborted.exists()):
                print(
                    f"HANDOVER_ABORTED role={role_canon} file={handover_file!r} "
                    "(missing/aborted/tombstoned/invalid handover filename)",
                    file=sys.stderr,
                )
                return 5
        for other, other_cid in _all_bound_role_cids().items():
            if other != role_canon and other_cid == cid:
                print(f"ROLE_BIND_REFUSED {cid} already serves as {other}", file=sys.stderr)
                return 5
        if any(x["cid"] == cid for x in load_lane_records()):
            print(f"ROLE_BIND_REFUSED {cid} runs a research lane; governance roles need their own conversation",
                  file=sys.stderr)
            return 5
        try:
            cur, alias_files, distinct_cids = _role_effective_id(role_canon, id_fname)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"ROLE_ID_UNREADABLE role={role_canon} err={exc}", file=sys.stderr)
            return 4
        if len(distinct_cids) > 1 and replace.strip() != cur:
            print(
                f"ROLE_BIND_REFUSED conflicting alias files for {role_canon} (effective={cur}, all={distinct_cids}); "
                f"pass --replace {cur} to migrate cleanly",
                file=sys.stderr,
            )
            return 5
        if cur and cur not in (cid, "UNREGISTERED_HUB") and replace.strip() != cur:
            print(f"ROLE_BIND_REFUSED {role_canon} names {cur}; once it is stopped pass --replace {cur}", file=sys.stderr)
            return 5
        try:
            data = json.loads(bfile.read_text(encoding="utf-8-sig")) if bfile.is_file() else {}
            data = data if isinstance(data, dict) else {}
        except ValueError:
            data = {}
        prev_gen = int((data.get(role_canon) or {}).get("generation") or 0) if isinstance(data.get(role_canon), dict) else 0
        new_gen = prev_gen if (cur == cid and prev_gen > 0) else (prev_gen + 1)
        data[role_canon] = {"cid": cid, "runtime": runtime, "generation": new_gen,
                            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "replaced": cur if cur != cid else ""}
        idf.parent.mkdir(parents=True, exist_ok=True)
        prev_idf_bytes: bytes | None = None
        if idf.is_file():
            try:
                prev_idf_bytes = idf.read_bytes()
            except OSError as exc:
                print(f"ROLE_ID_UNREADABLE role={role_canon} err={exc}", file=sys.stderr)
                return 4

        pid = os.getpid()
        idf_tmp = idf.with_name(f"{idf.name}.{pid}.tmp")
        rb_tmp = idf.with_name(f"{idf.name}.{pid}.rb.tmp") if prev_idf_bytes is not None else None
        bfile_tmp = bfile.with_name(f"{bfile.name}.{pid}.tmp")

        def _cleanup_staged(keep_rb: bool = False) -> None:
            for st in (idf_tmp, None if keep_rb else rb_tmp, bfile_tmp):
                if st is not None:
                    try:
                        st.unlink(missing_ok=True)
                    except OSError:
                        pass

        # Phase 1 (pre-stage): serialize metadata + pre-write all temp files (including rollback backup)
        # BEFORE mutating any live file so disk-full or UnicodeEncodeError never causes a half-commit.
        try:
            bfile_bytes = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            idf_bytes = cid.encode("utf-8")
            if rb_tmp is not None and prev_idf_bytes is not None:
                rb_tmp.write_bytes(prev_idf_bytes)
            idf_tmp.write_bytes(idf_bytes)
            bfile_tmp.write_bytes(bfile_bytes)
        except (OSError, ValueError, TypeError, UnicodeError) as exc:
            _cleanup_staged()
            print(f"ROLE_BIND_STAGE_FAILED role={role_canon} err={exc}", file=sys.stderr)
            return 4

        def _rollback_idf() -> bool:
            try:
                if rb_tmp is not None:
                    os.replace(rb_tmp, idf)
                else:
                    idf.unlink(missing_ok=True)
                return True
            except OSError as rb_exc:
                print(f"ROLE_BIND_ROLLBACK_FAILED role={role_canon} err={rb_exc}", file=sys.stderr)
                return False

        # Phase 2 (commit): atomic renames + readback verification; any failure rolls back via pre-staged rb_tmp.
        try:
            os.replace(idf_tmp, idf)
        except OSError as exc:
            _cleanup_staged()
            print(f"ROLE_BIND_COMMIT_FAILED role={role_canon} err={exc}", file=sys.stderr)
            return 4
        try:
            if _id_text(idf) != cid:
                rb_ok = _rollback_idf()
                _cleanup_staged(keep_rb=not rb_ok)
                print(f"ROLE_BIND_VERIFY_FAILED role={role_canon} file={idf.name}", file=sys.stderr)
                return 4
            os.replace(bfile_tmp, bfile)
        except (OSError, UnicodeError) as exc:
            rb_ok = _rollback_idf()
            _cleanup_staged(keep_rb=not rb_ok)
            print(f"ROLE_BIND_VERIFY_FAILED role={role_canon} err={exc}", file=sys.stderr)
            return 4
        if rb_tmp is not None:
            try:
                rb_tmp.unlink(missing_ok=True)
            except OSError:
                pass
        for fp in alias_files:
            try:
                if fp == idf or (fp.exists() and idf.exists() and os.path.samefile(fp, idf)):
                    continue
            except OSError:
                if fp == idf or fp.name.lower() == idf.name.lower():
                    continue
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
    print(f"ROLE_BOUND role={role_canon} cid={cid} runtime={runtime}" + (f" replaced={cur}" if cur and cur != cid else ""))
    return 0


def abort_handover(handover_file: str, cid: str, role: str = "", lane: str = "") -> int:
    """Atomically revoke a pending handover file under the same global lock order as bind_role/enroll_nv_lane.
    Returns 0 if old cid still owns the role/lane and the handover is revoked; 5 if taken over; 2 if invalid/missing."""
    cid_clean = cid.strip()
    role_clean = role.strip().lower()
    if role_clean == "all":
        role_clean = ""
    lane_clean = lane.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", cid_clean) or bool(role_clean) == bool(lane_clean):
        print(
            "--abort-handover requires --cid <old_cid> and exactly one of "
            "--role <auditor|controller|monitor|upgrade|idea-manager|im-<slug>|idea-manager-<tag>> or --lane <lane>",
            file=sys.stderr,
        )
        return 2
    if role_clean:
        resolved = _resolve_bindable_role(role_clean)
        if resolved is None:
            print(f"--abort-handover invalid --role {role_clean!r}", file=sys.stderr)
            return 2
        role_canon, id_fname = resolved
        hf = _resolve_handover_path(handover_file, owner_tag=role_canon)
        if hf is None:
            print(
                f"HANDOVER_INVALID file={handover_file!r} "
                f"(must be handover-{role_canon}-<...>.md residing directly in STATE_DIR)",
                file=sys.stderr,
            )
            return 2
        aborted = hf.with_name(hf.name + ".aborted")
        with _state_lock(_bindings_file()), _state_lock(NV_LANES_FILE):
            try:
                cur, _, _ = _role_effective_id(role_canon, id_fname)
            except (OSError, UnicodeDecodeError) as exc:
                print(f"ROLE_ID_UNREADABLE role={role_canon} err={exc}", file=sys.stderr)
                return 4
            if cur != cid_clean:
                print(f"HANDOVER_ALREADY_TAKEN_OVER role={role_canon} owner={cur} != {cid_clean}", file=sys.stderr)
                return 5
            if hf.is_file():
                os.replace(hf, aborted)
            elif not aborted.is_file():
                print(
                    f"HANDOVER_NOT_FOUND role={role_canon} file={hf.name} (neither handover file nor .aborted exists)",
                    file=sys.stderr,
                )
                return 2
        print(f"HANDOVER_ABORTED_OK role={role_canon} cid={cid_clean} file={aborted.name}")
        return 0
    hf = _resolve_handover_path(handover_file, owner_tag=lane_clean)
    if hf is None:
        print(
            f"HANDOVER_INVALID file={handover_file!r} "
            f"(must be handover-{lane_clean}-<...>.md residing directly in STATE_DIR)",
            file=sys.stderr,
        )
        return 2
    aborted = hf.with_name(hf.name + ".aborted")
    with _state_lock(_bindings_file()), _state_lock(NV_LANES_FILE):
        try:
            loaded = json.loads(NV_LANES_FILE.read_text(encoding="utf-8")) if NV_LANES_FILE.is_file() else {"lanes": []}
            lanes = loaded.get("lanes", []) if isinstance(loaded, dict) else []
        except (OSError, ValueError) as exc:
            print("LANE_BLOCKED", exc, file=sys.stderr)
            return 4
        target = next((x for x in lanes if x.get("name") == lane_clean and x.get("active", True)), None)
        cur = (target or {}).get("cid") or ""
        if cur != cid_clean:
            print(f"HANDOVER_ALREADY_TAKEN_OVER lane={lane_clean} owner={cur} != {cid_clean}", file=sys.stderr)
            return 5
        if hf.is_file():
            os.replace(hf, aborted)
        elif not aborted.is_file():
            print(
                f"HANDOVER_NOT_FOUND lane={lane_clean} file={hf.name} (neither handover file nor .aborted exists)",
                file=sys.stderr,
            )
            return 2
    print(f"HANDOVER_ABORTED_OK lane={lane_clean} cid={cid_clean} file={aborted.name}")
    return 0


def _hub_wait_beat(role: str, cid: str) -> None:
    try:
        _atomic_write_json(STATE_DIR / f"hub_wait_{role}.json", {"cid": cid, "pid": os.getpid(), "at": time.time()})
    except OSError:
        pass  # a heartbeat must never stop a hub from taking tickets


def wait_reviews(role: str, timeout: float = 14400.0, interval: float = 30.0, cid: str = "") -> int:
    """Zero-token blocking wait for a hub of any runtime. rc 0: tickets printed as JSON lines; 3: timeout; 4: queue
    unreadable; 6: --cid given and the role's id file names another conversation (do not review under its name)."""
    if role not in ("auditor", "controller"):
        print("--wait-reviews needs --role auditor|controller", file=sys.stderr)
        return 2
    deadline = time.monotonic() + timeout
    while True:
        if cid:
            try:
                cur = _id_text(STATE_DIR / ROLE_ID_FILES[role])
            except OSError:
                cur = cid  # unreadable for a moment: keep waiting, check again next round
            if cur != cid:
                print(f"HUB_NOT_REGISTERED role={role} id_file={cur or '(empty)'} cid={cid} "
                      f"(run --bind-role {role} --cid {cid} [--replace <old>] or stop this hub)")
                return 6
            _hub_wait_beat(role, cid)
        try:
            tickets = pending_reviews(role)
        except (OSError, ValueError) as exc:
            print(f"REVIEW_QUEUE_BLOCKED {exc} (preserved, verify backup before --restore-reviews)", file=sys.stderr)
            return 4
        if tickets:
            for t in tickets:
                print(json.dumps(t, ensure_ascii=False))
            return 0
        if time.monotonic() >= deadline:
            print("WAIT_REVIEWS_TIMEOUT", role)
            return 3
        time.sleep(max(0.0, min(interval, deadline - time.monotonic())))


def inspect_undelivered_cli(cid: str) -> int:
    brain_dir = Path(r"C:\Users\33539\.gemini\antigravity\brain")
    info = _scan_undelivered_for_cid(brain_dir, cid.strip(), time.time())
    print(f"UNDELIVERED_INSPECT cid={cid.strip()} count={info['count']} oldest_min={info['oldest_min']} conv_idle_min={info['conv_idle_min']}")
    for idx, it in enumerate(info["items"], 1):
        print(f"\n--- [{idx}/{info['count']}] msg={it['msg_id']} age={it['age_min']}m sender={it['sender']} ts={it['timestamp']} ---")
        print(it["body"][:2500])
    return 0


def load_lane_records() -> list[dict]:
    """Active lanes with their runtime (default antigravity) and, for other runtimes, the batch state they drive."""
    if NV_LANES_FILE.is_file():
        try:
            raw = json.loads(NV_LANES_FILE.read_text(encoding="utf-8"))
            lanes = []
            for item in raw if isinstance(raw, list) else raw["lanes"]:
                if isinstance(item, dict) and item.get("active", True) and item.get("cid"):
                    lanes.append(dict(name=str(item["name"]), tag=str(item.get("tag") or item["name"]).lower(),
                                      cid=str(item["cid"]), runtime=str(item.get("runtime") or "antigravity").lower(),
                                      state=str(item.get("state") or "")))
            return lanes  # An empty active set is intentional after delivery.
        except Exception:
            pass
    return [dict(name=n, tag=t, cid=c, runtime="antigravity", state="") for n, t, c in DEFAULT_NV_LANES]


def load_nv_lanes() -> list[tuple[str, str, str]]:
    return [(x["name"], x["tag"], x["cid"]) for x in load_lane_records()]


def _manager_id_map() -> dict[str, str]:
    out: dict[str, str] = {}
    if not STATE_DIR.is_dir():
        return out
    for p in sorted(STATE_DIR.glob("idea_manager_*_id.txt")):
        m = _MANAGER_ID_FILE_RE.match(p.name)
        if not m or not p.is_file():
            continue
        try:
            cid = _id_text(p)
        except (OSError, UnicodeDecodeError):
            continue
        if not cid:
            continue
        tag = m.group(1).lower().replace("_", "-")
        addr = tag if tag.startswith("im-") else f"idea-manager-{tag}"
        out[addr] = cid
    return out


def enroll_nv_lane(name: str, cid: str, track: str = "", retire: bool = False, runtime: str = "", state: str = "",
                   replace: str = "", owner: str = "", handover_file: str = "") -> int:
    with _state_lock(_bindings_file()), _state_lock(NV_LANES_FILE):
        return _edit_lane(name, cid, track, retire, runtime, state, replace, owner, handover_file)


def _edit_lane(name, cid, track, retire, runtime="", state="", replace="", owner="", handover_file=""):
    name_clean = name.strip()
    cid_clean = cid.strip()
    runtime_clean = runtime.strip().lower()
    state_clean = state.strip()
    owner_clean = owner.strip()
    if runtime_clean and not re.match(r"^[a-z][a-z0-9_-]{0,31}$", runtime_clean):
        print(f"ERROR: --runtime must be a short name such as codex, got {runtime!r}", file=sys.stderr)
        return 2
    if owner_clean and not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$", owner_clean):
        print(f"ERROR: --owner must be a valid manager address such as im-iclr, got {owner!r}", file=sys.stderr)
        return 2
    m_tag = re.match(r"^([a-zA-Z]+\d+)", name_clean)
    tag = (m_tag.group(1) if m_tag else name_clean).lower()
    now_iso = time.strftime("%Y-%m-%d %H:%M CST")

    data: dict = {"updated_at": now_iso, "lanes": []}
    if NV_LANES_FILE.is_file():
        try:
            loaded = json.loads(NV_LANES_FILE.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or not isinstance(loaded.get("lanes"), list):
                raise ValueError("invalid lane registry")
            data = loaded
        except (OSError, ValueError) as exc:
            print("LANE_BLOCKED", exc, file=sys.stderr)
            return 4

    lanes: list[dict] = data.setdefault("lanes", [])
    target = next((x for x in lanes if (cid_clean and x.get("cid") == cid_clean) or (name_clean and x.get("name") == name_clean)), None)
    if retire:
        if not target or (cid_clean and target.get("cid") != cid_clean):
            print(f"LANE_NOT_FOUND name={name_clean} cid={cid_clean}", file=sys.stderr)
            return 1
        target["active"] = False
        target["retired_at"] = now_iso
        data["updated_at"] = now_iso
        _atomic_write_json(NV_LANES_FILE, data)
        print(f"NV_LANE_RETIRED name={target.get('name')} cid={target.get('cid')}")
        return 0

    if not name_clean or not cid_clean:
        print("ERROR: --enroll-lane requires both lane name and --cid <conversation_id>", file=sys.stderr)
        return 2
    if handover_file.strip():
        hf = _resolve_handover_path(handover_file, owner_tag=name_clean)
        aborted = hf.with_name(hf.name + ".aborted") if hf is not None else None
        if hf is None or not hf.is_file() or (aborted is not None and aborted.exists()):
            print(
                f"HANDOVER_ABORTED lane={name_clean} file={handover_file!r} "
                "(missing/aborted/tombstoned/invalid handover filename)",
                file=sys.stderr,
            )
            return 5
    for role_name, role_cid in _all_bound_role_cids().items():
        if role_cid == cid_clean:
            print(f"LANE_REFUSED {cid_clean} is registered as {role_name}; a lane needs its own conversation",
                  file=sys.stderr)
            return 5
    if runtime_clean == "antigravity":
        runtime_clean = ""  # the default runtime is stored as no runtime field
    old_rt = str((target or {}).get("runtime") or "antigravity").lower()
    if (target and target.get("active", True) and target.get("cid") != cid_clean
            and replace.strip() != target.get("cid")):
        # P1-06: require conditional --replace <old_cid> for BOTH cross-runtime and same-runtime lane handover to prevent dual-write.
        code_tag = "LANE_HELD_BY_OTHER_RUNTIME" if old_rt != (runtime_clean or "antigravity") else "LANE_HELD_BY_OTHER_CID"
        print(f"{code_tag} name={target.get('name')} cid={target.get('cid')} runtime={old_rt} "
              f"(stop that conversation first, then pass --replace {target.get('cid')}; or pick another name)",
              file=sys.stderr)
        return 5
    if target and target.get("cid") != cid_clean and not runtime_clean and old_rt != "antigravity":
        target.pop("runtime", None)  # handed back to an Antigravity window: it is followed by transcript again
        target.pop("state", None)
    if target:
        target["name"] = name_clean
        target["tag"] = tag
        target["cid"] = cid_clean
        if track:
            target["track"] = track
        target["active"] = True
        target.pop("retired_at", None)
    else:
        target = {
            "name": name_clean,
            "tag": tag,
            "cid": cid_clean,
            "track": track or name_clean,
            "active": True,
        }
        lanes.append(target)
    # A lane run by another runtime (a Codex desktop thread driving a host) is followed through its batch state.
    if runtime_clean:
        target["runtime"] = runtime_clean
    if state_clean:
        target["state"] = state_clean
    if owner_clean:
        target["owner"] = owner_clean
    data["updated_at"] = now_iso
    _atomic_write_json(NV_LANES_FILE, data)
    active_cnt = sum(1 for x in lanes if x.get("active"))
    extra = "".join(f" {k}={target[k]}" for k in ("owner", "runtime", "state") if target.get(k))
    print(f"NV_LANE_ENROLLED name={name_clean} tag={tag} cid={cid_clean}{extra} active_lanes={active_cnt}")
    return 0


def _other_runtime_lane_line(lane: dict, now: float, stall_mins: float) -> str:
    """A lane on another runtime has no Antigravity transcript or inbox and cannot be nudged by send_message: show its
    batch state instead of MISSING. Its stalls and frozen claims are alerted in [5] like any other batch."""
    head = f"  [{lane['runtime'].upper()}] {lane['name']} ({lane['cid']})"
    sd = Path(lane["state"]) if lane["state"] else None
    if sd is None or not (sd / "batch_ledger.json").is_file():
        return f"{head} | state={lane['state'] or '(not given)'} | no batch ledger yet"
    led = _json_or(sd / "batch_ledger.json", None)
    if not isinstance(led, dict):
        return f"{head} | state={sd} | batch ledger unreadable (see [5])"
    try:
        row = _one_batch_state(sd, led, now, stall_mins, False)[0]
    except Exception as exc:
        return f"{head} | state={sd} | unreadable: {type(exc).__name__}"
    return (f"{head} | state={sd} | active={row['active']} agents={row['running']} unclaimed={row['unclaimed']} "
            f"frozen={row['frozen']} quiet={row['quiet_min']}m")


def check_nv_stalls(stall_mins: float = 20.0) -> int:
    """0-Token 单行巡检 NV1–NV5 活跃态：识别完赛后无在跑 GPU/后台任务且停滞 >stall_mins 的战线，供公共总管点对点催产。"""
    import urllib.request

    now = time.time()
    brain_dir = Path(r"C:\Users\33539\.gemini\antigravity\brain")
    lead_file = STATE_DIR / "lead_controller_id.txt"
    auditor_file = STATE_DIR / "early_auditor_id.txt"
    repo_mgr_file = STATE_DIR / "repo_manager_id.txt"
    lead_id = lead_file.read_text(encoding="utf-8").strip() if lead_file.is_file() else "(未登记)"
    auditor_id = auditor_file.read_text(encoding="utf-8").strip() if auditor_file.is_file() else "(未登记)"
    repo_mgr_id = repo_mgr_file.read_text(encoding="utf-8").strip() if repo_mgr_file.is_file() else "(未登记)"

    # 1) Active L40S jobs
    l40s_active: list[str] = []
    try:
        snap = get_l40s_status(max_age_s=60.0)
        for j in snap.get("jobs", []):
            if j.get("state") in ("running", "pending"):
                l40s_active.append(f"{j.get('job_id','')} {j.get('desc','')}".lower())
    except Exception:
        pass

    # 2) Active Colab background job
    colab_txt = ""
    if COLAB_ACTIVE_JOB_FILE.is_file():
        try:
            cd = json.loads(COLAB_ACTIVE_JOB_FILE.read_text(encoding="utf-8"))
            if isinstance(cd, dict) and cd.get("active"):
                colab_txt = f"{cd.get('remote_log','')} {cd.get('remote_json','')}".lower()
        except Exception:
            pass

    # 3) Active GPU Manager tasks
    gm_tasks: list[str] = []
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8765/api/overview", timeout=2.5) as resp:
            ov = json.loads(resp.read().decode("utf-8", "replace"))
            for n in ov.get("nodes", []):
                for ar in n.get("active_records") or []:
                    gm_tasks.append(f"{n.get('id')}:{ar.get('task_name','')}".lower())
                for qi in n.get("queued_items") or []:
                    gm_tasks.append(f"{n.get('id')}:{qi.get('task_name','')}".lower())
    except Exception:
        pass

    mgrs = _manager_id_map()
    mgr_suffix = f" | managers={','.join(sorted(mgrs))}" if mgrs else ""
    print(f"HANDSHAKE_ROSTER repo_manager={repo_mgr_id} | lead_controller_2.0={lead_id} | cold_water_auditor={auditor_id}{mgr_suffix}")
    stalled_list: list[str] = []

    lanes = load_lane_records()
    for lane in lanes:
        name, tag, cid = lane["name"], lane["tag"], lane["cid"]
        if lane["runtime"] != "antigravity":
            print(_other_runtime_lane_line(lane, now, stall_mins))
            continue
        tp = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not tp.is_file():
            print(f"  [{name}] MISSING transcript ({cid})")
            continue
        idle_m = (now - tp.stat().st_mtime) / 60.0
        reasons: list[str] = []
        for s in l40s_active:
            if tag in s:
                reasons.append("l40s_active")
                break
        if tag in colab_txt:
            reasons.append("colab_bg")
        for gt in gm_tasks:
            if tag in gt:
                reasons.append(f"gpu({gt})")
                break

        # Check open background tasks in tail of transcript.jsonl
        try:
            sz = tp.stat().st_size
            with tp.open("rb") as f:
                f.seek(max(0, sz - 49152))
                tail_lines = [ln for ln in f.read().decode("utf-8", "replace").splitlines() if ln.strip()]
            running_tids: set[str] = set()
            finished_tids: set[str] = set()
            for ln in tail_lines:
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                cnt = str(o.get("content") or "")
                for m in re.finditer(r"task id:\s*(\S+/task-\d+)", cnt):
                    running_tids.add(m.group(1).strip('\"\'.,'))
                for m in re.finditer(r'Task id\s+"([^"]+/task-\d+)"\s+finished', cnt):
                    finished_tids.add(m.group(1))
                if "No background tasks are currently running" in cnt:
                    running_tids.clear()
            open_tids = sorted(running_tids - finished_tids)
            if open_tids:
                reasons.append(f"bg_task({len(open_tids)})")
        except Exception:
            pass

        is_stalled = (not reasons) and (idle_m >= stall_mins)
        flag = "STALLED_NUDGE" if is_stalled else "ACTIVE_OK    "
        why = ",".join(reasons) if reasons else "no_active_gpu_or_bg_task"
        print(f"  [{flag}] {name} ({cid}) | last_step={idle_m:5.1f}m ago | {why}")
        if is_stalled:
            stalled_list.append(f"{name}:{cid}")

    if stalled_list:
        print(
            f"NUDGE_REQUIRED count={len(stalled_list)} targets={' '.join(stalled_list)} "
            "(action: send_message wakeup immediately — subagents/watchers may have dropped on service restart)"
        )
    else:
        n_ag = sum(1 for x in lanes if x["runtime"] == "antigravity")
        other = f"; {len(lanes) - n_ag} other-runtime lanes are listed above, their stalls are in [5]" if len(lanes) > n_ag else ""
        print(f"NUDGE_REQUIRED count=0 (all {n_ag} active Antigravity lanes running or within {stall_mins:.0f}m window{other})")

    # 4) Undelivered inbox check across governance hubs & active lanes (detects unloaded/offline windows!)
    undeliv_alerts: list[str] = []
    check_targets = [
        ("HUB:repo_manager", repo_mgr_id),
        ("HUB:lead_controller", lead_id),
        ("HUB:cold_water_auditor", auditor_id),
    ] + [(f"LANE:{x['name']}", x["cid"]) for x in lanes if x["runtime"] == "antigravity"]
    for role_label, tcid in check_targets:
        uinfo = _scan_undelivered_for_cid(brain_dir, tcid, now)
        if uinfo["count"] > 0 and uinfo["oldest_min"] >= 5.0:
            senders = sorted({it["sender"][:8] for it in uinfo["items"]})
            print(
                f"  [UNDELIVERED_ALERT] {role_label} ({tcid}) | undelivered={uinfo['count']} "
                f"oldest={uinfo['oldest_min']:.1f}m conv_idle={uinfo['conv_idle_min']:.1f}m | senders={','.join(senders)}"
            )
            undeliv_alerts.append(f"{role_label}({tcid[:8]}:{uinfo['count']}msgs/{uinfo['oldest_min']:.0f}m)")
    if undeliv_alerts:
        print(
            f"UNDELIVERED_ALERT_REQUIRED count={len(undeliv_alerts)} targets={' '.join(undeliv_alerts)} "
            "(WARNING: unloaded top-level conversations do NOT self-wake on send_message! Report to user to click/open or replace hub)"
        )
    else:
        print("UNDELIVERED_ALERT_REQUIRED count=0 (all hub & active-lane inboxes delivered)")

    if REVIEW_QUEUE_FILE.is_file():
        try:
            rq = json.loads(REVIEW_QUEUE_FILE.read_text(encoding="utf-8"))
            pend = [x for x in rq.get("items", []) if x.get("status") == "PENDING"]
            if pend:
                summary = ", ".join(f"{x.get('role')}:{x.get('idea_id')}@{x.get('version','legacy')}" for x in pend)
                print(f"PENDING_REVIEW_QUEUE count={len(pend)} items=[{summary}]")
        except Exception as exc:
            print("REVIEW_QUEUE_BLOCKED", exc)
    return 0


def _antigravity_context_tokens(log_dir: Path) -> int | None:
    """Latest real context token count (input_tokens + cache_read_tokens) from tail of transcript.jsonl.
    Returns None when transcript has no token metadata or is unreadable."""
    for fname in ("transcript.jsonl", "transcript_full.jsonl"):
        tf = log_dir / fname
        if not tf.is_file():
            continue
        try:
            with tf.open("rb") as fh:
                fh.seek(max(0, fh.seek(0, 2) - 262144))
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if '"input_tokens"' not in line and '"cache_read_tokens"' not in line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                in_tok = obj.get("input_tokens")
                if in_tok is None:
                    in_tok = usage.get("input_tokens")
                cr_tok = obj.get("cache_read_tokens")
                if cr_tok is None:
                    cr_tok = usage.get("cache_read_tokens")
                tok = int(in_tok or 0) + int(cr_tok or 0)
            except (ValueError, TypeError, AttributeError, OverflowError):
                continue
            if tok > 0:
                return tok
    return None


def _check_hub_context_watermarks(
    brain_dir: Path,
    threshold_kb: float = 1000.0,
    codex_ratio: float = 0.6,
    soft_tokens: int = 550_000,
    hard_tokens: int = 750_000,
) -> list[str]:
    warns: list[str] = []
    cid_re = re.compile(r"^[0-9A-Za-z_-]{6,64}$")
    mgr_re = re.compile(r"^idea_manager_([A-Za-z0-9][A-Za-z0-9_-]{0,40})_id\.txt$")
    addr_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
    brain_root = brain_dir.resolve()

    def _read_valid_cid(fp: Path) -> str | None:
        if not fp.is_file():
            return None
        raw = None
        for n in range(6):
            try:
                raw = fp.read_text(encoding="utf-8-sig")
                break
            except PermissionError:
                if n == 5:
                    return None
                time.sleep(0.05 * (n + 1))
            except (OSError, UnicodeDecodeError):
                return None
        if raw is None:
            return None
        try:
            cid = raw.strip()
            if not cid or not cid_re.fullmatch(cid):
                return None
            cid_dir = (brain_root / cid).resolve()
            if cid_dir.parent != brain_root:
                return None
            return cid
        except OSError:
            return None

    role_cids: list[tuple[str, str]] = []
    seen_roles: set[str] = set()
    for role_tag, fn in (
        ("repo_manager", "repo_manager_id.txt"),
        ("lead_controller", "lead_controller_id.txt"),
        ("cold_water_auditor", "early_auditor_id.txt"),
        ("pipeline_optimizer", "pipeline_optimizer_id.txt"),
    ):
        cid = _read_valid_cid(STATE_DIR / fn)
        seen_roles.add(role_tag)
        if cid:
            role_cids.append((role_tag, cid))
    try:
        # Mirror ar_mail.manager_id_map(): validate CID before binding normalized address; last valid file wins.
        mgr_resolved: dict[str, str] = {}
        single_cid = _read_valid_cid(STATE_DIR / "idea_manager_id.txt")
        if single_cid:
            mgr_resolved["idea-manager"] = single_cid
        for fp in sorted(STATE_DIR.glob("idea_manager_*_id.txt")):
            m = mgr_re.match(fp.name)
            if not m or not fp.is_file():
                continue
            tag = m.group(1).lower().replace("_", "-")
            rtag = tag if tag.startswith("im-") else f"idea-manager-{tag}"
            if not addr_re.match(rtag) or rtag in seen_roles or rtag == "idea-manager":
                continue
            cid = _read_valid_cid(fp)
            if cid:
                mgr_resolved[rtag] = cid
        for rtag, cid in mgr_resolved.items():
            role_cids.append((rtag, cid))
    except OSError:
        pass
    seen_cids: set[str] = set()
    for role_tag, cid in role_cids:
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        try:
            log_dir = brain_root / cid / ".system_generated" / "logs"
            tf_compact = log_dir / "transcript.jsonl"
            tf_full = log_dir / "transcript_full.jsonl"
            if tf_compact.is_file() or tf_full.is_file():
                tok = _antigravity_context_tokens(log_dir)
                if tok is not None:
                    if tok >= hard_tokens:
                        warns.append(f"{role_tag}({cid[:8]}:{tok // 1000}k>={hard_tokens // 1000}k tokens [HARD])")
                    elif tok >= soft_tokens:
                        warns.append(f"{role_tag}({cid[:8]}:{tok // 1000}k>={soft_tokens // 1000}k tokens [SOFT])")
                    continue
                tf = tf_compact if tf_compact.is_file() else tf_full
                kb = tf.stat().st_size / 1024.0
                if kb >= threshold_kb:
                    warns.append(f"{role_tag}({cid[:8]}:{kb:.0f}KB>={threshold_kb:.0f}KB)")
                continue
        except OSError:
            continue
        ctx = _codex_context_tokens(cid)
        if ctx and ctx[0] >= codex_ratio * ctx[1]:
            warns.append(f"{role_tag}({cid[:8]}:{ctx[0] // 1000}k/{ctx[1] // 1000}k tokens)")
    return warns


def _codex_sessions_root() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")) / "sessions"


def _codex_context_tokens(cid: str, root: Path | None = None) -> tuple[int, int] | None:
    """(tokens the next turn starts from, model context window) of a Codex desktop thread, read from the latest
    token_count event in the tail of its newest rollout file; None when not found or unreadable. Rollout size is
    not used: the file keeps everything before a compaction, the context does not."""
    try:
        root = _codex_sessions_root() if root is None else root
        if not cid or not re.fullmatch(r"[0-9A-Za-z_-]{8,64}", cid) or not root.is_dir():
            return None
        files = sorted(root.rglob(f"rollout-*-{cid}.jsonl"), key=lambda f: f.stat().st_mtime)
        if not files:
            return None
        with files[-1].open("rb") as fh:
            fh.seek(max(0, fh.seek(0, 2) - 262144))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if '"token_count"' not in line:
            continue
        try:
            info = (json.loads(line).get("payload") or {}).get("info") or {}
            last = info.get("last_token_usage") or {}
            used = int(last.get("total_tokens") or 0) or (int(last.get("input_tokens") or 0)
                                                          + int(last.get("output_tokens") or 0))
            window = int(info.get("model_context_window") or 0)
        except (ValueError, TypeError, AttributeError):
            continue
        if used > 0 and window > 0:
            return used, window
    return None


# States of a lane or review service under W the monitor must act on (ar_watch.py 0.2.3).
_CODEX_BAD = {"ALERT", "BLOCKED", "ERROR", "QUEUE_BLOCKED", "REPLACED", "UNBOUND", "REBIND_REQUIRED",
              "CHECKOUT_BLOCKED", "NEEDS_RECONCILE", "COMPLETED_WITH_ERRORS"}
_CODEX_LIVE = {"WAITING", "RUNNING"}  # a review service that takes tickets


def _read_status(path: Path) -> dict:
    """status.json is replaced every 20 s; on Windows a reader can meet the replace, so retry briefly."""
    for attempt in range(3):
        try:
            st = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(st, dict):
                raise ValueError("status.json is not an object")
            return st
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.05)
    raise OSError("unreachable")


def codex_watch_summary(watch_dir: Path, *, now: float | None = None, hours: float = 24.0,
                        stale_s: float = 120.0) -> dict:
    """One read of the Codex control root W: each lane/hub status.json (state, heartbeat age, its own alerts) and
    the token usage ar_watch recorded per CLI session in <dir>/sessions/*.json over the last `hours`. Alerts are the
    states the monitor must act on, an automatic pause, a heartbeat older than `stale_s` on a folder that is not
    STOPPED/PAUSED, and a deployed folder (settings.json) that never wrote a status. Never raises on one bad file."""
    now = time.time() if now is None else now
    res: dict = {"dirs": [], "alerts": [], "usage": {}, "sessions": 0, "found": watch_dir.is_dir()}
    if not res["found"]:
        return res
    cutoff = time.strftime("%Y%m%d-%H%M%S", time.localtime(now - hours * 3600))
    # A folder with a RETIRED marker belongs to a runtime that was switched off (2026-12-18: back to the
    # Antigravity roles; its scheduled task is disabled); its frozen status.json is history, not an alert.
    folders = sorted(x for x in watch_dir.iterdir()
                     if x.is_dir() and not (x / "RETIRED").exists()
                     and ((x / "status.json").is_file() or (x / "settings.json").is_file()))
    for d in folders:
        st: dict = {}
        if not (d / "status.json").is_file():
            state, age = "NO_STATUS", 0.0
        else:
            try:
                st = _read_status(d / "status.json")
                state = str(st.get("status") or "?")
                age = now - (d / "status.json").stat().st_mtime
            except (OSError, ValueError):
                state, age = "UNREADABLE", 0.0
        nr = st.get("needs_reconcile")
        own = st.get("alerts") if isinstance(st.get("alerts"), list) else []
        reason = str(st.get("reason") or "")
        row = dict(name=d.name, status=state, age=age, needs_reconcile=len(nr) if isinstance(nr, list) else 0,
                   alerts=len(own), reason=reason[:120])
        res["dirs"].append(row)
        if state in _CODEX_BAD or state in ("UNREADABLE", "NO_STATUS"):
            res["alerts"].append(f"CODEX_{state} {d.name}" + (f": {reason[:80]}" if reason else ""))
        elif state == "PAUSED" and not reason.startswith("manual pause"):
            res["alerts"].append(f"CODEX_AUTO_PAUSED {d.name}: {reason[:80]}")
        elif state not in ("STOPPED", "PAUSED") and age > stale_s:
            res["alerts"].append(f"CODEX_STALE {d.name} heartbeat {age / 60:.0f}m")
        if own and state != "ALERT":
            res["alerts"].append(f"CODEX_ALERT {d.name} ({len(own)})")
        if st.get("unregistered_hubs"):
            res["alerts"].append(f"CODEX_UNREGISTERED_HUBS {d.name}: {st['unregistered_hubs']}"[:160])
        if st.get("enrollment_error"):
            res["alerts"].append(f"CODEX_ENROLLMENT_ERROR {d.name}: {str(st['enrollment_error'])[:80]}")
        try:
            sessions = list((d / "sessions").glob("*.json")) if (d / "sessions").is_dir() else []
        except OSError:
            sessions = []
        for f in sessions:
            if f.name[:15] < cutoff:
                continue
            try:
                rec = json.loads(f.read_text(encoding="utf-8-sig"))
                usage = rec.get("usage") or {}
                if not isinstance(usage, dict):
                    continue
                vals = [int(usage.get(k) or 0) for k in ("input_tokens", "cached_input_tokens", "output_tokens")]
                role = str(rec.get("role") or "?")
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            res["sessions"] += 1
            u = res["usage"].setdefault(role, {"n": 0, "input": 0, "cached": 0, "output": 0})
            u["n"] += 1
            u["input"] += vals[0]
            u["cached"] += vals[1]
            u["output"] += vals[2]
    return res


def _codex_lines(res: dict, *, compact: bool) -> list[str]:
    if not res["found"]:
        return ["CODEX_WATCH none"]
    m = lambda v: f"{v / 1e6:.1f}M"
    tot = {k: sum(u[k] for u in res["usage"].values()) for k in ("input", "cached", "output")}
    states = " ".join(f"{d['name']}={d['status']}" for d in res["dirs"])
    head = (f"CODEX | {states or 'no lanes'} | tok24h in={m(tot['input'])} cached={m(tot['cached'])} "
            f"out={m(tot['output'])} n={res['sessions']}")
    if compact:
        return [head]
    lines = [head]
    for d in res["dirs"]:
        lines.append(f"  [{d['status']:<16}] {d['name']} heartbeat {d['age']:.0f}s ago"
                     + (f" needs_reconcile={d['needs_reconcile']}" if d["needs_reconcile"] else "")
                     + (f" alerts={d['alerts']}" if d["alerts"] else "")
                     + (f" reason={d['reason']}" if d["reason"] else ""))
    for role, u in sorted(res["usage"].items(), key=lambda kv: -kv[1]["input"]):
        lines.append(f"  tok24h {role:<10} n={u['n']} in={m(u['input'])} cached={m(u['cached'])} out={m(u['output'])}")
    lines += [f"  {a}" for a in res["alerts"]]
    return lines


def _review_backlog(now: float | None = None) -> tuple[int, float, set]:
    """(PENDING tickets, age in minutes of the oldest one, roles that have PENDING tickets) of the shared review
    queue. An unreadable or malformed queue counts as one ticket of unknown age (so it alerts) and never raises."""
    now = time.time() if now is None else now
    try:
        if not REVIEW_QUEUE_FILE.is_file():
            return 0, 0.0, set()
        items = json.loads(REVIEW_QUEUE_FILE.read_text(encoding="utf-8-sig")).get("items")
        if not isinstance(items, list):
            raise ValueError("items is not a list")
        ages, roles = [], set()
        for x in items:
            if not isinstance(x, dict):
                raise ValueError("ticket is not an object")
            if x.get("status") != "PENDING":
                continue
            roles.add(str(x.get("role") or ""))
            try:
                ages.append((now - calendar.timegm(time.strptime(str(x.get("submitted_at", "")),
                                                                 "%Y-%m-%dT%H:%M:%SZ"))) / 60.0)
            except (ValueError, OverflowError):
                ages.append(float("inf"))
        return len(ages), (max(ages) if ages else 0.0), roles
    except (OSError, ValueError, TypeError, AttributeError):
        return 1, float("inf"), {"?"}



_BATCH_STAGES = ("scope", "probe", "confirm", "refill")


def _json_or(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _one_batch_state(sd: Path, led: dict, now: float, stall_mins: float, detail: bool) -> tuple[dict, list[str], int]:
    unclaimed, claims, bad = [], [], []
    for req in sd.glob("*/*/*.request.json"):
        stage = req.name[:-len(".request.json")]
        if stage not in _BATCH_STAGES:
            continue
        tag = f"{req.parent.parent.name}@{req.parent.name}:{stage}"
        claim_p = req.with_name(f"{stage}.claim.json")
        answered = req.with_name(f"{stage}.json").exists()
        if not claim_p.exists():
            if not answered:
                unclaimed.append((now - req.stat().st_mtime, tag))
            continue
        c = _json_or(claim_p, None)
        if not isinstance(c, dict):
            bad.append(tag)
            c = {"status": "UNREADABLE"}
        status = str(c.get("status") or "UNKNOWN")
        # A frozen claim stays frozen even when a receipt sits next to it (the host moved it aside or never promoted it).
        if status == "PROMOTED" or (answered and status in ("DISPATCHED", "RUNNING")):
            continue
        claims.append(dict(tag=tag, status=status, age_min=round((now - claim_p.stat().st_mtime) / 60),
                           pid=c.get("agent_pid"), claimer=str(c.get("claimer") or "subagent"),
                           log=str(sd / "agent_logs" / f"{tag.replace('@', '_').replace(':', '_')}_{c.get('attempt')}.log")
                           if c.get("attempt") else ""))
    gpu = sum(1 for c in claims if c["status"] in ("DISPATCHED", "RUNNING") and c["tag"].endswith((":probe", ":confirm"))) \
        + sum(1 for _, t in unclaimed if t.endswith((":probe", ":confirm")))
    alerts = []
    stale = sorted((a, t) for a, t in unclaimed if a >= stall_mins * 60)
    if stale:
        alerts.append(f"BATCH_UNCLAIMED_STALL state={sd} n={len(stale)} oldest={round(stale[-1][0] / 60)}m "
                      f"first={stale[-1][1]} (no agent took these: is the orchestrator window and its watch alive?)")
    # Anything but DISPATCHED/RUNNING (frozen, unreadable, no status) holds its slot and no host takes it over.
    frozen = [c["tag"] for c in claims if c["status"] not in ("DISPATCHED", "RUNNING")]
    if frozen:
        alerts.append(f"BATCH_NEEDS_RECONCILE state={sd} {' '.join(frozen)} (slot held until checked by hand)")
    try:
        retry = float(led.get("refill_retry_at") or 0)
    except (TypeError, ValueError):
        retry = 0.0
    n = lambda k: len(led.get(k) or []) if isinstance(led.get(k), (list, dict)) else 0  # noqa: E731
    row = dict(state=str(sd), active=n("active"), cards=n("completed"), isolated=n("isolated_errors"),
               unclaimed=len(unclaimed), running=sum(1 for c in claims if c["status"] in ("DISPATCHED", "RUNNING")),
               frozen=len(frozen), refills=n("refills"),
               refill_backoff_min=round((retry - now) / 60) if retry > now else 0,
               quiet_min=round((now - (sd / "batch_ledger.json").stat().st_mtime) / 60))
    if detail:
        row["claims"] = claims
        row["unclaimed_list"] = [t for _, t in sorted(unclaimed, reverse=True)]
    return row, alerts, gpu


def batch_states_summary(scratch: Path, stall_mins: float = 20.0, max_age_h: float = 72.0,
                         detail: bool = False) -> dict:
    """Read-only view of every v2 batch state under `scratch` (depth <= 4) whose ledger moved in the last
    `max_age_h`: active ideas, requests no agent has taken, open claims (an Antigravity subagent or a host agent
    process each) and refill. Alerts only for what blocks a lane on its own: requests nobody claimed for
    `stall_mins` (the orchestrator window or its watch is gone) and frozen or unreadable claims. A damaged state is
    reported by path and never hides the healthy ones."""
    now = time.time()
    states, alerts, gpu_work = [], [], 0
    ledgers = [x for depth in range(1, 5) for x in scratch.glob("/".join(["*"] * depth) + "/batch_ledger.json")]
    for led_p in sorted(set(ledgers)):
        try:
            if now - led_p.stat().st_mtime > max_age_h * 3600:
                continue
            led = _json_or(led_p, None)
            if not isinstance(led, dict):
                alerts.append(f"BATCH_LEDGER_UNREADABLE {led_p}")
                continue
            row, row_alerts, gpu = _one_batch_state(led_p.parent, led, now, stall_mins, detail)
        except Exception as exc:  # one broken state must not hide the others
            alerts.append(f"BATCH_STATE_ERR {led_p.parent}: {type(exc).__name__}: {exc}")
            continue
        states.append(row)
        alerts += row_alerts
        gpu_work += gpu
    return {"states": states, "alerts": alerts, "gpu_work": gpu_work}


def _batch_lines(summary: dict) -> list[str]:
    out = [f"BATCH_STATES n={len(summary['states'])} gpu_work={summary['gpu_work']}"]
    for r in summary["states"]:
        out.append(f"  {r['state']} | active={r['active']} cards={r['cards']} isolated={r['isolated']} "
                   f"agents={r['running']} unclaimed={r['unclaimed']} frozen={r['frozen']} refills={r['refills']}"
                   f"{' backoff=' + str(r['refill_backoff_min']) + 'm' if r['refill_backoff_min'] else ''} quiet={r['quiet_min']}m")
        for c in r.get("claims", []):
            out.append(f"    [{c['status']:<15}] {c['tag']} {c['age_min']}m by={c['claimer']}"
                       f"{' pid=' + str(c['pid']) if c['pid'] else ''}{' log=' + c['log'] if c['log'] else ''}")
        for t in r.get("unclaimed_list", []):
            out.append(f"    [UNCLAIMED      ] {t}")
    return out + summary["alerts"]


def run_full_patrol(stall_mins: float = 20.0, force_l40s: bool = False, compact: bool = False,
                    review_stall_mins: float = 60.0) -> int:
    """单命令并行完成仓库管理 30 分钟全池巡检（--compact 无异常时只出三行心跳，W 下有 Codex 线时加一行 CODEX，有未读信时加一行 MAIL；含中枢上下文水位告警）。"""
    import concurrent.futures
    import io
    import urllib.request
    from contextlib import redirect_stdout

    repo_root = Path(r"c:\Users\33539\Desktop\auto\auto-research")

    def _p_l40s() -> str:
        try:
            snap = get_l40s_status(max_age_s=75.0, force_refresh=force_l40s)
            jobs = snap.get("jobs", [])
            active = [j for j in jobs if j["state"] in ("running", "pending")]
            recent = [j for j in jobs if j["state"] not in ("running", "pending")][-3:]
            max_p = _extract_max_slot_num(jobs)
            lines = [f"L40S_QUEUE (cached={snap.get('from_cache')}, at={snap.get('updated_iso')}, active={len(active)}, pending={sum(1 for j in active if j['state']=='pending')}, max_slot=P{max_p}):"]
            for j in recent + active:
                lines.append(f"  [{j['state']:<9}] {j['priority']} {j['job_id']} | {j['elapsed']} | {j['desc'][:70]}")
            return "\n".join(lines)
        except Exception as exc:
            return f"L40S_ERR: {exc}"

    def _p_colab() -> str:
        p1 = Path(r"c:\Users\33539\Desktop\auto\colab-grabber\colab_grabber.py")
        try:
            r = subprocess.run([sys.executable, "-X", "utf8", str(p1), "--daemon-status"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
            d = json.loads(r.stdout)
            snap = d.get("snapshot") or {}
            return (
                f"COLAB_STATUS cdp={d.get('cdp_online')} daemon_alive={d.get('daemon_alive')} "
                f"connected={snap.get('connected')} running_cells={snap.get('running_cells')} "
                f"bg_busy={d.get('gpu_busy_background')} schedulable_idle={d.get('schedulable_idle')} "
                f"bg_job={json.dumps(d.get('active_background_job'), ensure_ascii=False)}"
            )
        except Exception as exc:
            return f"COLAB_ERR: {exc}"

    def _p_gpumgr() -> str:
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        try:
            r = subprocess.run([sys.executable, "-X", "utf8", r"C:\Users\33539\gpu-manager\client.py", "status"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=5)
            return (r.stdout or r.stderr).strip()
        except Exception as exc:
            return f"GPUMGR_ERR: {exc}"

    def _p_g1_remote() -> str:
        cr_script = HERE / "colab_remote.py"
        if not cr_script.is_file():
            cr_script = repo_root / "scripts" / "offline_queue" / "colab_remote.py"
        if not cr_script.is_file():
            return ""
        try:
            r = subprocess.run(
                [sys.executable, "-X", "utf8", str(cr_script), "status", "--repo", str(repo_root)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
            )
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip().replace("COLAB_REMOTE_STATUS", "REMOTE_G1_POOL (boden-4090d + colab-g1)", 1)
            return f"REMOTE_G1_WARN: {(r.stderr or r.stdout).strip()[:120]}"
        except Exception as exc:
            return f"REMOTE_G1_WARN: {exc}"

    def _p_health_and_ledger() -> str:
        out = []
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open("http://127.0.0.1:8768/api/health", timeout=2.0) as resp:
                out.append(f"DASHBOARD_8768: HTTP {resp.status} {resp.read().decode('utf-8','replace').strip()}")
        except Exception as exc:
            out.append(f"DASHBOARD_8768_DOWN: {exc}")
        try:
            r = subprocess.run([sys.executable, "-X", "utf8", str(repo_root / "scripts" / "ledger_cli.py"), "status", "--active"], cwd=str(repo_root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
            out.append((r.stdout or r.stderr).strip())
        except Exception as exc:
            out.append(f"LEDGER_ERR: {exc}")
        return "\n".join(out)

    def _p_batches() -> dict:
        try:
            return batch_states_summary(repo_root / "_scratch", stall_mins=stall_mins)
        except Exception as exc:
            return {"states": [], "alerts": [f"BATCH_ERR: {exc}"], "gpu_work": 0}

    def _p_stalls() -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            check_nv_stalls(stall_mins=stall_mins)
        return buf.getvalue().strip()

    def _p_mail() -> tuple[str, list[str]]:
        # Shared mailbox of all runtimes and the still.fail side: push/pull remote mail (rate-limited, shared with
        # waiting conversations), then one line of unread counts. Mail unread for an hour is an alert.
        alerts: list[str] = []
        if not (STATE_DIR / "mail").is_dir():
            return "MAIL | off (run ar_mail.py sync once to enable)", []
        try:
            if __package__:
                from . import ar_mail
            else:
                import ar_mail
            res = ar_mail.sync(qdir=STATE_DIR, min_interval=ar_mail.SYNC_MIN_INTERVAL_S)
            errs = res["push"]["errors"] + res["pull"]["errors"]
            if errs:
                alerts.append(f"MAIL_SYNC_ERR {len(errs)}: {errs[0][:100]}")
            line, stale = ar_mail.patrol_line(qdir=STATE_DIR)
            return line, alerts + stale
        except Exception as exc:
            return "MAIL | unreadable", [f"MAIL_ERR {type(exc).__name__}: {str(exc)[:100]}"]

    import threading
    mail_res: list = []
    t_mail = threading.Thread(target=lambda: mail_res.append(_p_mail()), daemon=True)
    t_mail.start()
    try:  # unified GPU task queue (gpu_queue.py): local file read only
        if __package__:
            from . import gpu_queue
        else:
            import gpu_queue
        _prev_gq_dir = gpu_queue.QUEUE_DIR
        gpu_queue.QUEUE_DIR = STATE_DIR
        try:
            gq_lines, gq_alerts = gpu_queue.status_lines()
        finally:
            gpu_queue.QUEUE_DIR = _prev_gq_dir
    except Exception as exc:  # the only patrol must not die on the queue file
        gq_lines, gq_alerts = ["GPUQ | unreadable"], [f"GPUQ_ERR {type(exc).__name__}: {str(exc)[:100]}"]
    try:  # GPT delegation host (docs/GPT_BRIDGE.md): local file reads only
        if __package__:
            from . import gpt_bridge_host as _gb
        else:
            import gpt_bridge_host as _gb
        _prev_gb_dir = _gb.QUEUE_DIR
        _gb.QUEUE_DIR = STATE_DIR
        try:
            gb_line = _gb.status_line()
        finally:
            _gb.QUEUE_DIR = _prev_gb_dir
        gq_lines.append(gb_line)
        _reqs = [m for m in _gb.ar_mail.inbox("gpt", qdir=STATE_DIR) if _gb.is_request(m)] if (STATE_DIR / "mail").is_dir() else []
        if "CONFIG_ERROR" in gb_line:
            gq_alerts.append(f"GPTB_CONFIG_ERROR {gb_line} (修复 offline-queue\\gpt_bridge_config.json)")
        elif "reconcile=" in gb_line:
            gq_alerts.append(f"GPTB_RECONCILE_NEEDED {gb_line} (查 gpt_bridge_state.json 与原队列作业)")
        if _reqs and ("host=never" in gb_line or "DOWN" in gb_line):
            gq_alerts.append(f"GPTB_HOST_DOWN requests={len(_reqs)} (查计划任务 AutoResearch-GPT-Bridge 与 gpt_bridge.log)")
    except Exception as exc:  # noqa: BLE001
        gq_alerts.append(f"GPTB_ERR {type(exc).__name__}: {str(exc)[:100]}")
    # P2-04: check review_outbox.json for resolved-but-unnotified verdicts
    try:
        ob = _load_review_outbox()
        unsent = [k for k, v in (ob.get("items") or {}).items() if v.get("status") != "SENT"]
        if unsent:
            gq_alerts.append(f"REVIEW_OUTBOX_PENDING count={len(unsent)} keys={','.join(unsent[:4])} (跑 --flush-review-outbox)")
    except Exception as exc:  # noqa: BLE001
        gq_alerts.append(f"REVIEW_OUTBOX_ERR {type(exc).__name__}: {str(exc)[:100]}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        f_l40s = ex.submit(_p_l40s)
        f_colab = ex.submit(_p_colab)
        f_g1 = ex.submit(_p_g1_remote)
        f_gm = ex.submit(_p_gpumgr)
        f_hl = ex.submit(_p_health_and_ledger)
        f_st = ex.submit(_p_stalls)
        f_bt = ex.submit(_p_batches)
        res_l40s = f_l40s.result()
        res_colab = f_colab.result()
        res_g1 = f_g1.result()
        res_gm = f_gm.result()
        res_hl = f_hl.result()
        res_stalls = f_st.result()
        res_bt = f_bt.result()
    t_mail.join(timeout=150)
    mail_line, mail_alerts = mail_res[0] if mail_res else ("MAIL | sync still running", ["MAIL_SYNC_SLOW (>150s)"])

    # L40S is the first card to keep busy (钱磊): idle while research GPU work is in flight means routing or its
    # queue daemon is off, not a lack of work. Judged from a fresh full read, not the cached tail shown in [1].
    live = l40s_live_counts()
    live_line = ("L40S_LIVE unreadable" if live is None else
                 f"L40S_LIVE running={live['running']} pending={live['pending']} "
                 f"daemon={'up' if live['daemon_alive'] else 'DOWN pid=' + live['daemon_pid']}")
    if res_bt["gpu_work"]:
        if live is None:
            res_bt["alerts"].append("L40S_UNREADABLE (full queue read failed; cannot tell whether L40S is fed)")
        elif not live["daemon_alive"]:
            res_bt["alerts"].append(f"L40S_DAEMON_DOWN pid={live['daemon_pid']} gpu_work={res_bt['gpu_work']} "
                                    "(queued work never starts: restart the l40s-1 queue daemon)")
        elif live["running"] + live["pending"] == 0:
            res_bt["alerts"].append(f"L40S_IDLE gpu_work={res_bt['gpu_work']} (check why dispatches skip --node auto)")

    brain_dir = Path(r"C:\Users\33539\.gemini\antigravity\brain")
    try:
        rot_warns = _check_hub_context_watermarks(
            brain_dir, threshold_kb=1000.0, soft_tokens=550_000, hard_tokens=750_000
        )
    except Exception as exc:  # the only patrol must not die on one unreadable thread file
        rot_warns = [f"watermark_error({type(exc).__name__})"]
    rot_line = (
        f"HUB_ROTATION_RECOMMENDED count={len(rot_warns)} targets={' '.join(rot_warns)} (rotate to fresh window to avoid O(N^2) context tax)"
        if rot_warns
        else ""
    )

    # Codex control root W: lane/hub heartbeats and 24h token use in one read, so the monitor does not open each
    # status.json. With the review services on, PENDING tickets are normal; only a backlog older than
    # review_stall_mins (or an unhealthy hub, reported by the CODEX line) is an alert.
    watch_dir = Path(os.environ.get("AUTO_RESEARCH_WATCH_DIR") or (repo_root.parent / ".cache" / "gpt-pipeline" / "watch"))
    try:
        res_cx = codex_watch_summary(watch_dir)
    except Exception as exc:
        res_cx = {"found": True, "dirs": [], "alerts": [f"CODEX_ERR: {exc}"], "usage": {}, "sessions": 0}
    pend_n, pend_age, pend_roles = _review_backlog()
    hubs = {d["name"]: d for d in res_cx["dirs"]}
    # A role is reviewed by whichever runtime its id file names: a GPT review service under W, or a conversation
    # (Antigravity, or any runtime) blocked in --wait-reviews --cid. A GPT service replaced by such a conversation
    # is expected to sit in REPLACED; it is an alert only when the id file names nobody we can account for.
    now_p = time.time()
    hub_live: dict = {}
    for r in ("auditor", "controller"):
        try:
            cur = _id_text(STATE_DIR / ROLE_ID_FILES[r])
        except OSError:
            cur = "(unreadable)"
        owner = _json_or(watch_dir / f"hub-{r}" / "owner.json", {})
        service = f"hub-{r}" in hubs and hubs[f"hub-{r}"]["status"] in _CODEX_LIVE and hubs[f"hub-{r}"]["age"] <= 120.0
        beat = _json_or(STATE_DIR / f"hub_wait_{r}.json", {})
        try:
            beat_age = now_p - float(beat.get("at") or 0) if isinstance(beat, dict) else float("inf")
        except (TypeError, ValueError):
            beat_age = float("inf")
        waiting = bool(cur) and isinstance(beat, dict) and beat.get("cid") == cur and beat_age <= 5400.0
        try:
            other = bool(cur) and role_runtime(r) not in ("", "unknown", "codex")
        except OSError:
            other = False
        if cur and isinstance(owner, dict) and owner.get("thread_id") == cur:
            hub_live[r] = service
        else:
            hub_live[r] = waiting if other else (service or waiting)
        if other:
            res_cx["alerts"] = [a for a in res_cx["alerts"] if a != f"CODEX_REPLACED hub-{r}"
                                and not a.startswith(f"CODEX_REPLACED hub-{r}:")]
    hubs_on = all(hub_live.get(r, False) for r in pend_roles)
    review_alert = pend_n > 0 and (not hubs_on or pend_age >= review_stall_mins)

    if compact:
        has_alert = (
            "NUDGE_REQUIRED count=0" not in res_stalls
            or "UNDELIVERED_ALERT_REQUIRED count=0" not in res_stalls
            or review_alert
            or bool(res_cx["alerts"])
            or "REVIEW_QUEUE_BLOCKED" in res_stalls
            or "DASHBOARD_8768: HTTP 200" not in res_hl
            or any(err_tok in (res_l40s + res_colab + res_gm + res_hl) for err_tok in ("L40S_ERR:", "COLAB_ERR:", "GPUMGR_ERR:", "LEDGER_ERR:"))
            or bool(rot_warns)
            or bool(res_bt["alerts"])
            or bool(mail_alerts)
            or bool(gq_alerts)
        )
        if not has_alert:
            l40s_head = live_line  # the fresh full read; [1]'s cached tail can miss active jobs
            gm_head = res_gm.splitlines()[0] if res_gm else "GPU_OK"
            led_head = next((ln for ln in res_hl.splitlines() if ln.startswith("LEDGER_SUMMARY")), "LEDGER_OK")
            m_g1 = re.search(r"in_flight=(\d+)", res_g1 or "")
            g1_tag = f" | g1_inflight={m_g1.group(1)}" if m_g1 else ""
            print(f"PATROL_COMPACT_OK | {l40s_head}")
            print(f"POOL | {gm_head} | colab_idle={'schedulable_idle=True' in res_colab}{g1_tag}")
            print(f"STATE | {led_head} | stalls=0 undelivered=0 pending_reviews={pend_n} | batches={len(res_bt['states'])} "
                  f"agents={sum(r['running'] for r in res_bt['states'])} gpu_work={res_bt['gpu_work']}")
            if res_cx["found"]:
                print("\n".join(_codex_lines(res_cx, compact=True)))
            if "unread none" not in mail_line and not mail_line.startswith("MAIL | off"):
                print(mail_line)
            print("\n".join(gq_lines))
            return 0

    print("=== [1] L40S QUEUE ===")
    print(live_line)
    print(res_l40s)
    print("=== [2] COLAB & GPU POOL ===")
    print(res_colab)
    if res_g1:
        print(res_g1)
    print(res_gm)
    print("=== [3] NV LANES STALL & HANDSHAKE CHECK ===")
    print(res_stalls)
    if rot_line:
        print(rot_line)
    print("=== [4] DASHBOARD :8768 & ACTIVE LEDGER ===")
    print(res_hl)
    print("=== [5] V2 BATCH STATES ===")
    print("\n".join(_batch_lines(res_bt)))
    print("=== [6] CODEX LANES & REVIEW SERVICES ===")
    print("\n".join(_codex_lines(res_cx, compact=False)))
    if review_alert:
        print(f"REVIEW_BACKLOG count={pend_n} oldest={pend_age:.0f}m roles={','.join(sorted(pend_roles))} "
              f"(services_live={hubs_on}, threshold {review_stall_mins:.0f}m)")
    print("=== [7] MAIL (all runtimes + still.fail) ===")
    print("\n".join([mail_line] + [f"  {a}" for a in mail_alerts]))
    print("=== [8] GPU TASK QUEUE (gpu_queue.py) ===")
    print("\n".join(gq_lines + [f"  {a}" for a in gq_alerts]))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="零 LLM Token 远端实验完赛单次唤醒监听器 & 缓存状态查询")
    p.add_argument("--l40s-status", action="store_true", help="读取 75s 共享缓存或刷新 l40s-1 队列摘要（秒回）")
    p.add_argument("--force-refresh", action="store_true", help="配合 --l40s-status / --full-patrol 强制刷新远端状态")
    p.add_argument("--alloc-l40s-slot", default="", help="原子分配唯一递增的 L40S 队列槽位号 P<N> 与 job_id（防并发撞号）")
    p.add_argument("--check-nv-stalls", action="store_true", help="巡检 NV1–NV5 是否存在无在跑作业且停滞超时的战线")
    p.add_argument("--enroll-lane", default="", help="原子注册新自动探索战线名称（如 NV9 / NV3-2.0）至 nv_lanes.json，需配合 --cid")
    p.add_argument("--retire-lane", default="", help="原子退役战线名称或 conversationId（置 active=false）")
    p.add_argument("--cid", default="", help="配合 --enroll-lane / --enqueue-review / --bind-role / --wait-reviews 传入本对话 ID")
    p.add_argument("--track", default="", help="配合 --enroll-lane 传入赛道简述")
    p.add_argument("--owner", default="", help="配合 --enroll-lane 传入所属分总管地址（如 im-iclr / im-jepa / im-a2rsim）")
    p.add_argument("--runtime", default="", help="配合 --enroll-lane / --bind-role：运行时名（antigravity 默认，codex 等），战线按其 state 列出")
    p.add_argument("--state", default="", help="配合 --enroll-lane --runtime：该战线当前批次 state 的绝对路径（换批次时重新登记）")
    p.add_argument("--inspect-undelivered", default="", help="读取指定掉线会话未投递收件箱（messages/undelivered）全文以便新窗口无损接棒")
    p.add_argument("--enqueue-review", default="", help="持久化登记待初审/待总控交接课题 ID（防审查/总控窗口掉线丢单）")
    p.add_argument("--resolve-review", default="", help="初审官或总控结单销账课题 ID")
    p.add_argument("--lane", default="", help="配合 --enqueue-review 传入稳定战线名 sender_lane")
    p.add_argument("--resolver-cid", default="", help="配合 --resolve-review 锁内复核当前审查官身份与非自签")
    p.add_argument("--notify", action="store_true", help="配合 --resolve-review 在结单后立即投递 review_outbox 回执信")
    p.add_argument("--flush-review-outbox", action="store_true", help="幂等补发 review_outbox.json 中已裁未通知的审稿回执")
    p.add_argument("--list-reviews", action="store_true", help="查看持久化待审/待交接队列")
    p.add_argument("--bind-role", default="", help="登记任意运行时的 auditor|controller|monitor|upgrade|idea-manager|im-<slug>|idea-manager-<tag> 对话（配合 --cid，已有别人时须 --replace 原 ID）")
    p.add_argument("--replace", default="", help="配合 --bind-role / --enroll-lane：确认原对话已停后接替它的 ID")
    p.add_argument("--handover-file", default="", help="配合 --bind-role / --enroll-lane：锁内校验该交接单仍有效（未被 --abort-handover 撤销），防超时迟到接管")
    p.add_argument("--abort-handover", default="", help="与 --bind-role / --enroll-lane 同锁：若仍归 --cid 所有则原子撤销交接单为 .aborted（返回 0），已被接管返回 5")
    p.add_argument("--wait-reviews", action="store_true", help="零 token 阻塞等待本角色新待审单（任意运行时的 hub 通用），配合 --role/--timeout；带 --cid 时 id 文件不是自己即返回 6 并写在岗心跳")
    p.add_argument("--timeout", type=float, default=14400.0, help="配合 --wait-reviews 的最长等待秒数")
    p.add_argument("--evidence-version", default="", help="Immutable evidence version for enqueue/resolve")
    p.add_argument("--restore-reviews", action="store_true", help="Restore a verified snapshot only if missing/corrupt")
    p.add_argument("--role", default="all", help="配合 --enqueue-review/--resolve-review/--list-reviews 指定 auditor|controller|all")
    p.add_argument("--dir", default="", help="配合 --enqueue-review 传入实验目录路径（如 experiments/nv5_08_rh_gasp）")
    p.add_argument("--verdict", default="", help="配合 --resolve-review 传入裁决结果（如 PASS / MIRAGE_DETECTED / ACCEPTED）")
    p.add_argument("--note", default="", help="配合 --enqueue-review / --resolve-review 传入简注")
    p.add_argument("--all", action="store_true", help="配合 --list-reviews 显示含已结单的全部记录")
    p.add_argument("--full-patrol", action="store_true", help="仓库管理 30m 巡检专用：单命令 <3.5s 并行汇总全池算力、看板、台账与战线停滞")
    p.add_argument("--batches", default=None, nargs="?", const="",
                   help="只读列出各 v2 批次 state：在途题、未认领请求、每个在跑的子代理/宿主 agent（pid 与日志）、补题；可传 _scratch 路径")
    p.add_argument("--compact", action="store_true", help="配合 --full-patrol：全绿无告警时只出三行心跳（W 下有 Codex 线时加一行 CODEX），有告警自动展开")
    p.add_argument("--review-stall-mins", type=float, default=60.0,
                   help="配合 --full-patrol：审稿服务在跑时，最老的待审票超过这么多分钟才算告警（默认 60）")
    p.add_argument("--stall-mins", type=float, default=20.0, help="配合 --check-nv-stalls / --full-patrol 的停滞催产阈值分钟数（默认 20）")
    p.add_argument("--l40s-job", default="", help="阻塞等待 l40s-1 指定 job_id/priority 完赛后单次退出")
    p.add_argument("--ssh-host", default="", help="直连 GPU 节点别名（如 4090-C / 4090-D）")
    p.add_argument("--colab-wait", action="store_true", help="零 Token 监听 Colab L4 后台守护进程并自动备份日志/结果")
    p.add_argument("--pid", type=int, default=None, help="直连节点或 Colab 后台进程 PID")
    p.add_argument("--remote-json", default=None, help="远端或 Colab 预期产出的结果 JSON 路径")
    p.add_argument("--remote-log", default=None, help="远端或 Colab 运行日志路径")
    p.add_argument("--local-json", default=None, help="配合 --colab-wait 自动原子拉回落盘的本地 JSON 路径")
    p.add_argument("--local-log", default=None, help="配合 --colab-wait 定期静默备份的本地日志路径")
    p.add_argument("--backup-every", type=int, default=180, help="Colab 静默本地备份间隔秒数（默认 180s = 3min，0 Token）")
    p.add_argument("--interval", type=int, default=60, help="静默轮询间隔秒数（默认 60s，0 LLM Token）")
    p.add_argument("--max-wait", type=int, default=14400, help="最大等待秒数（默认 14400s = 4h）")
    args = p.parse_args()

    if (args.enroll_lane or args.retire_lane or args.alloc_l40s_slot or args.enqueue_review or args.resolve_review
            or args.restore_reviews or args.bind_role or args.flush_review_outbox or args.abort_handover):
        if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
            p.error("mutation requires AUTO_RESEARCH_MODE=explore")
    if args.abort_handover:
        return abort_handover(args.abort_handover, args.cid, role=args.role, lane=args.lane)
    if args.flush_review_outbox:
        res = flush_review_outbox(qdir=STATE_DIR)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if not res["errors"] else 1
    if args.restore_reviews:
        return manage_review_queue("restore")
    if args.enroll_lane:
        return enroll_nv_lane(args.enroll_lane, args.cid, args.track, retire=False, runtime=args.runtime, state=args.state,
                              replace=args.replace, owner=args.owner, handover_file=args.handover_file)

    if args.retire_lane:
        return enroll_nv_lane(args.retire_lane, args.cid, retire=True)

    if args.inspect_undelivered:
        return inspect_undelivered_cli(args.inspect_undelivered)

    if args.enqueue_review:
        role_eff = "auditor" if args.role == "all" else args.role
        return manage_review_queue("enqueue", version=args.evidence_version, idea_id=args.enqueue_review, role=role_eff,
                                   sender_cid=args.cid, sender_lane=args.lane, exp_dir=args.dir, note=args.note)

    if args.resolve_review:
        role_eff = "" if args.role == "all" else args.role
        return manage_review_queue("resolve", version=args.evidence_version, idea_id=args.resolve_review, role=role_eff,
                                   sender_cid=args.cid, resolver_cid=args.resolver_cid or args.cid,
                                   exp_dir=args.dir, verdict=args.verdict, note=args.note, notify=bool(args.notify))

    if args.list_reviews:
        return manage_review_queue("list", role=args.role, show_all=bool(args.all))

    if getattr(args, "wait_reviews", False):
        return wait_reviews(args.role, timeout=args.timeout, cid=args.cid)

    if args.bind_role:
        return bind_role(args.bind_role, args.cid, args.runtime, args.replace, handover_file=args.handover_file)

    if args.batches is not None:
        root = Path(args.batches) if args.batches else Path(r"c:\Users\33539\Desktop\auto\auto-research") / "_scratch"
        print("\n".join(_batch_lines(batch_states_summary(root, stall_mins=args.stall_mins, detail=True))))
        return 0
    if args.full_patrol:
        return run_full_patrol(stall_mins=args.stall_mins, force_l40s=bool(args.force_refresh), compact=bool(args.compact),
                               review_stall_mins=args.review_stall_mins)

    if args.check_nv_stalls:
        return check_nv_stalls(args.stall_mins)

    if args.alloc_l40s_slot:
        res = alloc_l40s_slot(args.alloc_l40s_slot)
        print(f"L40S_SLOT_ALLOCATED slot={res['slot']} priority={res['priority']} job_id={res['job_id']} prev_max=P{res['previous_max']}")
        return 0

    if args.l40s_status:
        snap = get_l40s_status(force_refresh=args.force_refresh)
        jobs = snap.get("jobs", [])
        active = [j for j in jobs if j["state"] in ("running", "pending")]
        recent = [j for j in jobs if j["state"] not in ("running", "pending")][-4:]
        max_p = _extract_max_slot_num(jobs)
        if SLOT_WATERMARK_FILE.is_file():
            try:
                max_p = max(max_p, int(SLOT_WATERMARK_FILE.read_text(encoding="utf-8").strip()))
            except Exception:
                pass
        print(f"L40S_QUEUE (cached={snap.get('from_cache')}, at={snap.get('updated_iso')}, active={len(active)}, max_slot=P{max_p}):")
        for j in recent + active:
            print(f"  [{j['state']:<9}] {j['priority']} {j['job_id']} | {j['elapsed']} | {j['desc'][:72]}")
        return 0

    if args.l40s_job:
        return wait_l40s_job(args.l40s_job, max(30, args.interval), args.max_wait)

    if args.colab_wait:
        return wait_colab_job(
            args.pid,
            args.remote_json,
            args.remote_log,
            args.local_json,
            args.local_log,
            max(25, args.interval),
            max(60, args.backup_every),
            args.max_wait,
        )

    if args.ssh_host:
        return wait_ssh_job(args.ssh_host, args.pid, args.remote_json, args.remote_log, max(20, args.interval), args.max_wait)

    p.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
