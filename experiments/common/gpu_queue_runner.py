"""Always-on Zero-Idle GPU Job Queue Runner for Auto-Research (pure stdlib)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

TZ_CST = timezone(timedelta(hours=8))


def now_cst() -> str:
    return datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")


class QueueStore:
    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.state_path = self.work_dir / "queue_state.json"
        self.lock_path = self.work_dir / "queue.lock"

    def _acquire_lock(self, timeout_s: float = 10.0) -> None:
        t0 = time.time()
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return
            except FileExistsError:
                if time.time() - t0 > timeout_s:
                    # Break stale lock
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                time.sleep(0.05)

    def _release_lock(self) -> None:
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    def load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"daemon_pid": None, "updated_at": now_cst(), "jobs": []}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {"daemon_pid": None, "updated_at": now_cst(), "jobs": []}

    def save(self, state: dict[str, Any]) -> None:
        state["updated_at"] = now_cst()
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def mutate(self, fn):
        self._acquire_lock()
        try:
            st = self.load()
            res = fn(st)
            self.save(st)
            return res
        finally:
            self._release_lock()


def add_job(store: QueueStore, job_id: str, name: str, cmd: str, cwd: str, priority: int, replace: bool) -> dict[str, Any]:
    def _op(st: dict[str, Any]) -> dict[str, Any]:
        jobs = st.setdefault("jobs", [])
        if replace:
            jobs[:] = [j for j in jobs if not (j["id"] == job_id and j["status"] != "running")]
        elif any(j["id"] == job_id for j in jobs):
            raise ValueError(f"Job id '{job_id}' already exists (use --replace to overwrite)")
        log_file = str(store.work_dir / "logs" / f"{job_id}.log")
        job = {
            "id": job_id,
            "name": name or job_id,
            "cmd": cmd,
            "cwd": cwd or str(store.work_dir),
            "priority": priority,
            "status": "pending",
            "pid": None,
            "returncode": None,
            "log": log_file,
            "added_at": now_cst(),
            "started_at": None,
            "finished_at": None,
            "elapsed_s": None,
        }
        jobs.append(job)
        return job

    return store.mutate(_op)


def run_daemon(store: QueueStore, poll_s: float = 0.5) -> None:
    running_proc: subprocess.Popen | None = None
    running_job_id: str | None = None
    running_t0: float = 0.0
    stop_flag = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    # Mark stale running jobs from crashed previous daemon as failed
    def _init_daemon(st: dict[str, Any]) -> None:
        st["daemon_pid"] = os.getpid()
        for j in st.get("jobs", []):
            if j["status"] == "running":
                j["status"] = "interrupted"
                j["finished_at"] = now_cst()

    store.mutate(_init_daemon)
    print(f"[{now_cst()}] GPU Queue Daemon started (pid={os.getpid()}, dir={store.work_dir})", flush=True)

    while not stop_flag:
        # Check active process
        if running_proc is not None:
            rc = running_proc.poll()
            if rc is not None:
                elapsed = round(time.time() - running_t0, 1)
                jid = running_job_id

                def _finish(st: dict[str, Any]) -> None:
                    for j in st.get("jobs", []):
                        if j["id"] == jid:
                            j["status"] = "done" if rc == 0 else "failed"
                            j["returncode"] = rc
                            j["finished_at"] = now_cst()
                            j["elapsed_s"] = elapsed
                            j["pid"] = None
                            break

                store.mutate(_finish)
                print(f"[{now_cst()}] Job {jid} finished rc={rc} elapsed={elapsed}s", flush=True)
                running_proc = None
                running_job_id = None
                # Immediately loop without sleep to launch next queued job with 0-second idle gap!
                continue
            else:
                # Heartbeat update every ~10s
                time.sleep(poll_s)
                continue

        # Pick next pending job (highest priority = smallest priority number, then FIFO)
        def _pop_next(st: dict[str, Any]) -> dict[str, Any] | None:
            pending = [j for j in st.get("jobs", []) if j["status"] == "pending"]
            if not pending:
                return None
            pending.sort(key=lambda j: (int(j.get("priority", 10)), j.get("added_at", "")))
            chosen = pending[0]
            chosen["status"] = "running"
            chosen["started_at"] = now_cst()
            return dict(chosen)

        next_job = store.mutate(_pop_next)
        if next_job is None:
            time.sleep(poll_s)
            continue

        log_path = Path(next_job["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "ab", buffering=0)
        header = f"\n=== [{now_cst()}] START {next_job['id']} ({next_job['name']}) ===\nCMD: {next_job['cmd']}\n\n".encode("utf-8")
        log_fh.write(header)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        running_t0 = time.time()
        running_job_id = next_job["id"]
        running_proc = subprocess.Popen(
            ["bash", "-lc", next_job["cmd"]],
            cwd=next_job["cwd"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        log_fh.close()
        pid = running_proc.pid

        def _set_pid(st: dict[str, Any]) -> None:
            for j in st.get("jobs", []):
                if j["id"] == running_job_id:
                    j["pid"] = pid
                    break

        store.mutate(_set_pid)
        print(f"[{now_cst()}] Launched job {running_job_id} (pid={pid})", flush=True)


def show_status(store: QueueStore, as_json: bool = False) -> None:
    st = store.load()
    if as_json:
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return
    print(f"Daemon PID: {st.get('daemon_pid')} | Updated: {st.get('updated_at')}")
    jobs = st.get("jobs", [])
    if not jobs:
        print("(queue empty)")
        return
    for j in jobs:
        el = f"{j['elapsed_s']}s" if j.get("elapsed_s") is not None else ("running" if j["status"] == "running" else "-")
        print(f"  [{j['status']:10s}] P{j.get('priority',10)} {j['id']:24s} | {el:>8s} | {j['name']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Idle GPU Queue Runner")
    ap.add_argument("--work_dir", default="/root/auto_queue")
    sub = ap.add_subparsers(dest="action", required=True)

    sub.add_parser("daemon")
    p_st = sub.add_parser("status")
    p_st.add_argument("--json", action="store_true")

    p_add = sub.add_parser("add")
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--name", default="")
    p_add.add_argument("--cmd", required=True)
    p_add.add_argument("--cwd", default="")
    p_add.add_argument("--priority", type=int, default=10)
    p_add.add_argument("--replace", action="store_true")

    args = ap.parse_args()
    if args.action == "add" and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("new jobs require AUTO_RESEARCH_MODE=explore")
    store = QueueStore(Path(args.work_dir))

    if args.action == "daemon":
        run_daemon(store)
    elif args.action == "status":
        show_status(store, as_json=args.json)
    elif args.action == "add":
        job = add_job(store, args.id, args.name, args.cmd, args.cwd, args.priority, args.replace)
        print(f"Queued {job['id']} (P{job['priority']}): {job['name']}")


if __name__ == "__main__":
    main()
