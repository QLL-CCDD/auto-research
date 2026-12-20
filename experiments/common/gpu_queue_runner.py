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
                    try:
                        owner = int(self.lock_path.read_text())
                    except FileNotFoundError:
                        continue
                    if proc_birth(owner):
                        raise TimeoutError("queue lock is held by a live process")
                    self.lock_path.unlink(missing_ok=True)
                time.sleep(0.05)

    def _release_lock(self) -> None:
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    def load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"daemon_pid": None, "updated_at": now_cst(), "jobs": []}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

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


def add_job(store: QueueStore, job_id: str, name: str, cmd: str, cwd: str, priority: int, replace: bool, resource_kind: str = "auto") -> dict[str, Any]:
    def _op(st: dict[str, Any]) -> dict[str, Any]:
        jobs = st.setdefault("jobs", [])
        if any(j["id"]==job_id and j["status"]=="running" for j in jobs):
            raise ValueError("cannot replace a running job")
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
            "resource": resource_kind,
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



# Single daemon. All jobs keep their existing id, cwd, command, log and receipt.
import ast
import hashlib
import shlex
import re
from functools import lru_cache

PROFILES = {
    # Profiles bind all input hashes AND normalized argument list, not job names.
    "b4fba25551deee440fafcc3715b34ddb384a7cbfeaaa5d6e70fbcf94bbdeb5b1": "cpu",   # P1015
    "a4a09a29ba4c5d0f895486e003cbd6f1f8e2ef578f645d963bb6e3c84b1cb30f": "gpu",   # P1014
    "f74a1ae95fc55a8c8e18e5a25f569ce3de503e1169df69a8ab3a5a47789fc9d6": "gpu",   # P1017
    "b732b1434c0a1539fd974b2d3f98f7722b2ea86b9bab32a06c062af7d485c4ee": "light", # P1016
    "4b618f86d415fea0514de709d401fdcf6553db640ace7a5b95855bbc2dd73529": "light", # P1018
    "603bea90e46afc413ee86a9a3ec41631afdf8c2d0f0b98c7598b8e6a6bfe586a": "light", # P1005
    "f1ee9a184f35c845c8eda05171b449d429755c011a58ed14ccf5c506030f35ae": "light", # P1008
    "78c379a92a3d63bca5ce92b670fd2105a529b9d281d4e8a98ae9612e1bda4e2c": "light", # P1013
}
WRAPPER = "fe3916d73f8716a013956fb2a67eb5f67d77ceff233ffc0b2aa105db3c860cb3"
TIMING = re.compile(r"(?i)(?:^|[^a-z0-9])(fps|timing|latency|throughput|wall[_-]?clock|benchmark|exclusive)(?:$|[^a-z0-9])")

@lru_cache(maxsize=256)
def manifest(cmd, cwd):
    try:
        words = shlex.split(cmd)
        if words[:6] != ["env","CUDA_VISIBLE_DEVICES=0","PYTHONUNBUFFERED=1",
                          "PYTHONPATH=/root/gpufree-data/pydeps:/root/gpufree-data/pydeps_mw",
                          "/opt/conda/bin/python","-c"] or len(words) != 7:
            return None
        src, args = words[-1].split("_remote_run(*")
        if hashlib.sha256(src.encode()).hexdigest() != WRAPPER or not args.endswith(")"):
            return None
        attempt, files, argv, out = ast.literal_eval(args[:-1])
        if Path(cwd).name != attempt or not re.fullmatch("[0-9a-f]{32}",attempt):
            return None
        if Path(out).name != out or argv[0] not in files:
            return None
        norm = [v.replace(cwd, "{cwd}") for v in argv]
        sig = hashlib.sha256(json.dumps([files,norm],sort_keys=True).encode()).hexdigest()
        return sig,attempt,out,argv
    except (ValueError, TypeError, SyntaxError, AttributeError, IndexError, KeyError, RecursionError):
        return None

def resource(j):
    m = manifest(j["cmd"],j["cwd"])
    if TIMING.search(j["name"]+" "+j["id"]+" "+(" ".join(m[3]) if m else j["cmd"])):
        return "exclusive"
    kind = j.get("resource","auto")
    if kind=="auto":
        kind=PROFILES.get(m[0],"exclusive") if m else "exclusive"
    return kind if kind in ("light","cpu","gpu") else "exclusive"

def cpu_command(cmd):
    # The verified wrapper sets CUDA_VISIBLE_DEVICES=0 inside the command.
    if cmd.startswith("env CUDA_VISIBLE_DEVICES=0 "):
        cmd=cmd.replace("env CUDA_VISIBLE_DEVICES=0 ","env CUDA_VISIBLE_DEVICES= ",1)
    return 'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'+cmd

def gpu_sample():
    try:
        def smi(query):
            return subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"],
                    text=True,stderr=subprocess.DEVNULL,timeout=3).strip()
        util,used,free=map(int,smi("--query-gpu=utilization.gpu,memory.used,memory.free").split(","))
        apps=[int(v) for v in smi("--query-compute-apps=used_gpu_memory").splitlines()]
        return util,used,free,apps
    except (OSError,subprocess.SubprocessError,ValueError):
        return None

def idle(s):
    # Preserve the external-job guard and fail closed on bad telemetry.
    return bool(s and s[0]<10 and s[1]<2000 and s[2]>=4096 and sum(s[3])<4000
                and not any(v>50 for v in s[3]))

def light_sample(s):
    return bool(s and s[0]<=45 and 200<=s[1]<=4096 and s[2]>=16384
                and len([v for v in s[3] if v>50])==1 and max(s[3])<=4096)

def choose(active, pending, gpu_idle, can_pair, serial=False):
    if len(active)>=2 or not pending or (active and serial):
        return None
    pending=sorted(pending,key=lambda j:(int(j["priority"]),j["added_at"]))
    running=[j["lane"] for j in active]
    if "exclusive" in running:
        return None
    for j in pending:
        lane=resource(j)
        if lane=="exclusive":
            return j if not running and gpu_idle else None
        if lane=="cpu":
            if "cpu" not in running:
                return j
            continue
        if not any(r in ("gpu","light") for r in running):
            if gpu_idle:
                return j
        elif lane=="light" and running==["light"] and can_pair and not active[0].get("paired"):
            return j
        # One bounded backfill per light job. Never jump an exclusive barrier.
    return None

def proc_birth(pid):
    try:
        fields=Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")",1)[1].split()
        return None if fields[0]=="Z" else fields[19]
    except (OSError,TypeError,ValueError,IndexError):
        return None

def receipt(j):
    m=manifest(j["cmd"],j["cwd"])
    if not m:
        return None
    try:
        root=Path(j["cwd"])
        attempt,rc,digest=json.loads((root/".done").read_text())
        if m[1]!=attempt or type(rc)!=int:
            return None
        if rc:
            return rc
        if not digest or hashlib.sha256((root/m[2]).read_bytes()).hexdigest()!=digest:
            return 1
        return 0
    except (OSError,ValueError,TypeError):
        return None

def run_daemon(store, poll_s=0.5):
    import fcntl
    handle=(store.work_dir/"runner.singleton").open("a")
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=False
    def drain(*args):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,drain)
    signal.signal(signal.SIGINT,drain)
    live={}
    def init(st):
        other=st.get("daemon_pid")
        if other and other!=os.getpid() and proc_birth(other):
            if b"gpu_queue_runner.py" in Path(f"/proc/{other}/cmdline").read_bytes():
                raise RuntimeError("another daemon still owns the queue")
        for j in st["jobs"]:
            if j["status"]=="running":
                j.setdefault("lane",resource(j))
                j.setdefault("birth",proc_birth(j.get("pid")))
                live[j["id"]]=(dict(j),None)
        st["daemon_pid"]=os.getpid()
    store.mutate(init)
    print(f"[{now_cst()}] dual-v1 pid={os.getpid()} inherited={list(live)}",flush=True)
    history=[]
    next_check=0
    def finish(j,rc):
        elapsed=round(time.time()-j["launch_epoch"],1) if "launch_epoch" in j else round(
            time.time()-datetime.strptime(j["started_at"],"%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CST).timestamp(),1)
        def record(st):
            row=next(r for r in st["jobs"] if r["id"]==j["id"] and r["status"]=="running")
            row.update(status=("interrupted" if rc is None else "done" if rc==0 else "failed"),
                       returncode=rc,finished_at=now_cst(),elapsed_s=elapsed,pid=None)
        store.mutate(record)
        print(f"[{now_cst()}] Job {j['id']} finished rc={rc} elapsed={elapsed}s",flush=True)
    while live or not stop:
        for jid,(j,p) in list(live.items()):
            if p is not None:
                rc=p.poll()
                if rc is None:
                    continue
            else:
                birth=proc_birth(j.get("pid"))
                if birth and (not j.get("birth") or birth==j["birth"]):
                    continue
                rc=receipt(j)
            finish(j,rc)
            del live[jid]
            history.clear()
            next_check=0
        if stop or len(live)>=2 or time.monotonic()<next_check:
            time.sleep(poll_s)
            continue
        active=[x[0] for x in live.values()]
        pending=[r for r in store.load()["jobs"] if r["status"]=="pending"]
        next_check=time.monotonic()+2
        if not pending:
            history.clear()
            continue
        s=gpu_sample() if not active or active[0]["lane"] in ("light","cpu") else None
        if active and active[0]["lane"]=="light" and light_sample(s):
            history=(history+[s[0]])[-15:]
        else:
            history.clear()
        pair=len(history)==15 and 8<=sum(history)/15<=35
        serial=(store.work_dir/"serial.only").exists()
        candidate=choose(active,pending,idle(s),pair,serial)
        if not candidate or stop:
            continue
        def claim(st):
            if st["daemon_pid"]!=os.getpid() or stop:
                return None
            if {r["id"] for r in st["jobs"] if r["status"]=="running"} != set(live):
                raise RuntimeError("unexpected queue owner or running job")
            row=choose(active,[r for r in st["jobs"] if r["status"]=="pending"],idle(s),pair,
                       (store.work_dir/"serial.only").exists())
            if not row or row["id"]!=candidate["id"]:
                return None
            row.update(status="running",started_at=now_cst(),lane=resource(row),
                       launch_epoch=time.time(),overlap_with=list(live))
            if active:
                prior=next(r for r in st["jobs"] if r["id"]==active[0]["id"])
                prior.setdefault("overlap_with",[]).append(row["id"])
                if prior["lane"]==row["lane"]=="light":
                    prior["paired"]=active[0]["paired"]=row["paired"]=True
                    row["admission_util_pct"]=history.copy()
            return dict(row)
        j=store.mutate(claim)
        if not j:
            continue
        cmd=j["cmd"]
        argv=["bash","-lc",cmd]
        if j["lane"]=="cpu":
            argv=["nice","-n","10","bash","-lc",cpu_command(cmd)]
        try:
            with open(j["log"],"ab",buffering=0) as log:
                log.write(f"\n=== [{now_cst()}] START {j['id']} lane={j['lane']} overlap={list(live)} ===\n".encode())
                p=subprocess.Popen(argv,cwd=j["cwd"],stdout=log,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,PYTHONUNBUFFERED="1"))
        except OSError as e:
            print(f"launch failed {j['id']}: {e}",flush=True)
            finish(j,127)
            continue
        j.update(pid=p.pid,birth=proc_birth(p.pid))
        live[j["id"]]=(j,p)
        def mark(st):
            row=next(r for r in st["jobs"] if r["id"]==j["id"] and r["status"]=="running")
            row.update(pid=j["pid"],birth=j["birth"])
        store.mutate(mark)
        print(f"[{now_cst()}] Launched job {j['id']} (pid={p.pid}) lane={j['lane']} overlap={j['overlap_with']}",flush=True)
        history.clear()
        next_check=0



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
    # Keep both long-running jobs visible in the 25-line cache.
    for j in sorted(jobs, key=lambda r: r["status"]=="running"):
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

    p_add.add_argument("--resource", choices=["auto","cpu","gpu","light","exclusive"], default="auto",
                        help="Reviewed CPU-only, GPU+CPU, light GPU sharing, or full isolation. Unknown auto jobs run alone.")
    args = ap.parse_args()
    if args.action == "add" and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("new jobs require AUTO_RESEARCH_MODE=explore")
    store = QueueStore(Path(args.work_dir))

    if args.action == "daemon":
        run_daemon(store)
    elif args.action == "status":
        show_status(store, as_json=args.json)
    elif args.action == "add":
        job = add_job(store, args.id, args.name, args.cmd, args.cwd, args.priority, args.replace, args.resource)
        print(f"Queued {job['id']} (P{job['priority']}): {job['name']}")


if __name__ == "__main__":
    main()
