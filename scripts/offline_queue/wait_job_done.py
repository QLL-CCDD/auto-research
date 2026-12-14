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
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED_STATE_DIR = Path(r"C:\Users\33539\Desktop\auto\offline-queue")
STATE_DIR = SHARED_STATE_DIR if SHARED_STATE_DIR.is_dir() else HERE
CACHE_FILE = STATE_DIR / "l40s_queue_cache.json"
LOCK_FILE = STATE_DIR / ".l40s_cache.lock"
FAST_JUMP_FILE = STATE_DIR / ".fast_jump_host.txt"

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
    ("4090_first_use", "/root/miniconda3/envs/sim311/bin/python"),
    ("qianlei-2", "/root/miniconda3/bin/python"),
    ("4090-A", "python3"),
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


def _exec_l40s(cmd: str, timeout: int = 25) -> str:
    l40s_pw = _load_l40s_pw()
    b64_cmd = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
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
    inner_fail_tokens = (
        "could not resolve hostname",
        "temporary failure in name resolution",
        "connection timed out",
        "connection refused",
        "no route to host",
        "kex_exchange_identification",
        "permission denied",
    )
    last_err = ""
    for jhost, jpy in _ordered_jumps():
        try:
            proc = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
                    "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=1",
                    jhost, f"{jpy} -",
                ],
                input=remote_py,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + 8,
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
            last_err = f"[{jhost} rc={proc.returncode}] {err_msg[:120]}"
        except Exception as exc:
            last_err = f"[{jhost}] {str(exc)[:100]}"
    raise RuntimeError(f"L40S jump failed: {last_err}")


def get_l40s_status(max_age_s: float = 45.0, force_refresh: bool = False) -> dict:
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
        if not jobs:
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


def wait_l40s_job(target: str, interval_s: int, max_wait_s: int) -> int:
    t0 = time.monotonic()
    needle = target.strip().lower()
    ever_seen = False
    miss_streak = 0
    while time.monotonic() - t0 < max_wait_s:
        try:
            snap = get_l40s_status(max_age_s=min(45.0, interval_s * 0.6))
            jobs = snap.get("jobs", [])
            matched = [
                j for j in jobs
                if needle in j["job_id"].lower() or needle == j["priority"].lower()
            ]
            if matched:
                ever_seen = True
                miss_streak = 0
                latest = matched[-1]
                if latest["state"] not in ("pending", "running"):
                    print(
                        f"L40S_JOB_FINISHED job={latest['job_id']} priority={latest['priority']} "
                        f"state={latest['state']} elapsed={latest['elapsed']}"
                    )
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
    sys.path.insert(0, r"C:\Users\33539\Desktop\auto\colab-grabber")
    import cdp_client  # noqa: E402

    targets = [
        t for t in cdp_client.list_targets("127.0.0.1", 9222)
        if t.get("type") == "page" and "colab.research.google.com" in (t.get("url") or "")
    ]
    if not targets:
        return False, "NO_COLAB_TAB"
    page = cdp_client.CDPPage(targets[0]["webSocketDebuggerUrl"], timeout=20.0)
    try:
        st = page.evaluate("window.__COLAB_GRABBER__ ? window.__COLAB_GRABBER__.inspect() : {state:'no_helper'}")
        if not isinstance(st, dict) or st.get("state") != "connected":
            return False, f"NOT_CONNECTED:{st}"
        c0_busy = page.evaluate(
            """
            (() => {
              const c0 = document.querySelector('.cell.code');
              if (!c0) return 'NO_CELL';
              return (c0.classList.contains('running') || c0.classList.contains('pending')) ? 'BUSY' : 'IDLE';
            })()
            """
        )
        if c0_busy != "IDLE":
            return False, f"CELL0_{c0_busy}"
    finally:
        page.close()

    import colab_exec  # noqa: E402
    rc, out = colab_exec._run_code_in_cell0(probe_py, timeout_s=timeout_s, poll_s=1.5)
    return (rc == 0), out


def wait_colab_job(
    pid: int | None,
    remote_json: str | None,
    remote_log: str | None,
    local_json: str | None,
    local_log: str | None,
    interval_s: int,
    backup_every_s: int,
    max_wait_s: int,
) -> int:
    """零 LLM Token 监听 Colab start_new_session 后台作业：定期静默备份日志/结果，完赛单次退出唤醒 Agent。"""
    if not pid and not remote_json:
        print("ERROR: --colab-wait 模式下必须至少提供 --pid 或 --remote-json", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    last_backup = 0.0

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
finished = j_exists or (pid is not None and not alive)

res = {{"alive": alive, "json_ready": j_exists, "finished": finished, "log_tail": "", "log_b64": "", "json_b64": ""}}
if r_log and pathlib.Path(r_log).is_file():
    raw_log = pathlib.Path(r_log).read_bytes()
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

    print(f"COLAB_WAIT_TIMEOUT pid={pid} after {max_wait_s}s", file=sys.stderr)
    return 3


def main() -> int:
    p = argparse.ArgumentParser(description="零 LLM Token 远端实验完赛单次唤醒监听器 & 缓存状态查询")
    p.add_argument("--l40s-status", action="store_true", help="读取 45s 共享缓存或刷新 l40s-1 队列摘要（秒回）")
    p.add_argument("--force-refresh", action="store_true", help="配合 --l40s-status 强制刷新远端状态")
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

    if args.l40s_status:
        snap = get_l40s_status(force_refresh=args.force_refresh)
        active = [j for j in snap.get("jobs", []) if j["state"] in ("running", "pending")]
        recent = [j for j in snap.get("jobs", []) if j["state"] not in ("running", "pending")][-4:]
        print(f"L40S_QUEUE (cached={snap.get('from_cache')}, at={snap.get('updated_iso')}, active={len(active)}):")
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
