#!/usr/bin/env python3
"""Dispatch one experiment on an existing remote node. See REMOTE_RUN.md."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1].resolve()
if not (REPO_ROOT / "scripts/audit_preflight.py").is_file():
    REPO_ROOT = HERE.parent / "auto-research"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BANNED_NODES = {"4090_youxian1", "4090_youxian2", "westd", "westd:48571", "featurize-3", "local"}
NODE_PYTHON = {
    "4090_first_use": "/root/miniconda3/envs/sim311/bin/python",
    "qianlei-2": "/root/miniconda3/bin/python",
    "4090-A": "python3",
    "4090-C": "python3",
    "4090-D": "python3",
    "l40s-1": "/opt/conda/bin/python",
    "colab": "python3",
}
SSH_BASE_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=2",
]
GPU_MANAGER_CLI = Path(r"C:\Users\33539\gpu-manager\client.py")


def _select_auto_node() -> str:
    """Pick an idle non-banned node from local GPU Manager (:8765)."""
    import urllib.request

    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8765/api/overview", timeout=2.5) as resp:
            ov = json.loads(resp.read().decode("utf-8", "replace"))
        for n in ov.get("nodes", []):
            nid = str(n.get("id") or "")
            if nid not in NODE_PYTHON or nid in BANNED_NODES or not n.get("online"):
                continue
            gpus = n.get("gpus") or []
            active_recs = n.get("active_records") or []
            if gpus and not active_recs:
                g0 = gpus[0]
                if float(g0.get("memory_used_mib", 99999)) < 2500 and float(g0.get("utilization_gpu", 100)) < 20:
                    return nid
    except Exception:
        pass
    raise RuntimeError("no verified idle node; specify --node for a managed queue")


def _gpu_manager_call(args_list: list[str]) -> None:
    if not GPU_MANAGER_CLI.is_file():
        return
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    try:
        r = subprocess.run(
            [sys.executable, "-X", "utf8", str(GPU_MANAGER_CLI), *args_list],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=8,
        )
        if r.returncode:
            print(f"GPU_MANAGER_WARN {args_list[0]} rc={r.returncode}", file=sys.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"GPU_MANAGER_WARN {args_list[0]} {type(exc).__name__}", file=sys.stderr)


def _run_preflight_strict(exp_dir: Path, stage: str = "confirm") -> None:
    from scripts import audit_preflight as ap

    rep = ap.audit_dir(exp_dir, strict=True)
    # The first probe produces the numbers for the manifest. Keep all other gates.
    if stage == "probe" and not (exp_dir / "audit_manifest.json").exists():
        rep.errors = [e for e in rep.errors if not (
            e.startswith("[G24] ") and " has no audit_manifest.json (" in e)]
    failures = rep.errors + [w for w in rep.warns if w.startswith(("[G5]", "[G6]", "[G8]", "[G14]", "[G34]"))]
    if failures:
        raise RuntimeError("PREFLIGHT_BLOCKED: " + "; ".join(failures[:3]))


def _remote_run(attempt, files, argv, result):
    """Sent to the remote Python, independent of the dispatcher's dependencies."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    if any(sha(name) != expected for name, expected in files.items()):
        raise RuntimeError("input checksum mismatch")
    # Keep legacy flat imports and package imports on the same verified bytes.
    common = Path("experiments/common")
    common.mkdir(parents=True, exist_ok=True)
    for package in (common.parent, common):
        (package / "__init__.py").touch()
    for name in ("tier1_harness.py", "stage0_3d_runners.py"):
        if name in files:
            os.link(name, common / name)
    if Path(result).exists():
        raise FileExistsError(result)
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    rc = subprocess.call([sys.executable, "-u", *argv])
    digest = sha(result) if not rc and Path(result).is_file() else None
    tmp = Path(".done.tmp")
    tmp.write_text(json.dumps([attempt, rc, digest]), encoding="utf-8")
    tmp.replace(".done")
    sys.exit(rc or (0 if digest else 1))


def _launch(args, state, pending, uploads, command):
    """Reserve just before the first operation that might start remote work."""
    import wait_job_done as watcher

    node, rdir = state["node"], state["rdir"]
    rlog = f"{rdir}/run.log"
    if node == "colab":
        import colab_sync as sync
        for src in uploads:
            if sync.cmd_upload(argparse.Namespace(local_path=src, remote_path=f"{rdir}/{src.name}")):
                raise RuntimeError(f"upload failed: {src.name}")
    elif node == "l40s-1":
        import l40s_exec as queue
        for src in uploads:
            queue.upload_file(src, f"{rdir}/{src.name}")
        slot = watcher.alloc_l40s_slot(args.task + "_" + state["attempt"][:12])
        job = state["job"] = slot["job_id"]
        rlog = f"/workspace/auto_queue/logs/{job}.log"
        add = shlex.join([NODE_PYTHON[node], "/workspace/auto_queue/gpu_queue_runner.py",
                          "--work_dir", "/workspace/auto_queue", "add", "--id", job,
                          "--name", args.task, "--cmd", command, "--cwd", rdir,
                          "--priority", str(slot["priority"])])
    else:
        ssh = ["ssh", "-n", *SSH_BASE_OPTS, node]
        subprocess.run([*ssh, f"mkdir -p {rdir}"], check=True, timeout=20)
        subprocess.run(["scp", *SSH_BASE_OPTS, *map(str, uploads), f"{node}:{rdir}/"],
                       check=True, timeout=120)

    with pending.open("x", encoding="utf-8") as handle:
        json.dump(state, handle)
    try:
        if node == "colab":
            out = sync.run_cell0(f"""
import subprocess
with open({rlog!r}, 'xb') as _log:
    _p = subprocess.Popen(['bash', '-c', {command!r}], cwd={rdir!r},
                          stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
print('REMOTE_PID=' + str(_p.pid))
""", timeout_s=60)
        elif node == "l40s-1":
            if f"Queued {job} " not in queue.run_remote(add, timeout=45):
                raise RuntimeError("missing queue acknowledgement")
            return
        else:
            launch = f"cd {rdir} || exit 1; nohup bash -c {shlex.quote(command)} >run.log 2>&1 </dev/null & echo REMOTE_PID=$!"
            out = subprocess.run([*ssh, launch], check=True, capture_output=True, text=True,
                                 timeout=25).stdout
        match = re.fullmatch(r"REMOTE_PID=([1-9]\d*)", out.strip())
        if not match:
            raise RuntimeError("missing remote PID")
        state["pid"] = int(match.group(1))
        tmp = pending.with_suffix(".pending.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(pending)
    finally:
        # A lost acknowledgement can still mean a live job. Keep it accounted for.
        _gpu_manager_call(["start", "--task", args.task, "--node", node, "--gpu", args.gpu,
                           "--project", "auto-research", "--pid", str(state["pid"] or 0),
                           "--vram-mib", str(args.vram_mib), "--log", rlog,
                           "--note", "attempt=" + state["attempt"]])


def _harvest(args, state, pending, rjson, local):
    import wait_job_done as watcher

    node, rdir, attempt = state["node"], state["rdir"], state["attempt"]
    pid, job = state["pid"], state["job"]
    if node == "colab":
        import colab_sync as sync
    elif node == "l40s-1":
        import l40s_exec as queue
    rlog = f"{rdir}/run.log"
    marker = f"{rdir}/.done"
    terminal = False
    status = "failed"
    with tempfile.TemporaryDirectory(dir=local.parent) as scratch:
        receipt = Path(scratch) / "receipt"
        result = Path(scratch) / "result"
        try:
            # The old watchers also return zero for PID death/failed queue jobs.
            # Watch the wrapper's terminal receipt, never an experiment checkpoint.
            interval = max(20, args.interval)
            if node == "colab":
                log = local.with_name(f"{local.name}.{attempt}.log")
                rc = watcher.wait_colab_job(pid, marker, rlog, str(receipt), str(log),
                                           interval, 180, args.max_wait, log_tail_bytes=8192)
            elif node == "l40s-1":
                rc = watcher.wait_l40s_job(job, max(30, interval), args.max_wait)
            else:
                rc = watcher.wait_ssh_job(node, pid, marker, rlog, interval, args.max_wait)
            if rc:
                print(f"REMOTE_WAIT_FAILED attempt={attempt} wait_rc={rc} dir={rdir}", file=sys.stderr)
                return rc

            def pull(src, dst):
                if node == "colab":
                    if sync.cmd_pull(argparse.Namespace(remote_path=src, local_path=dst)):
                        raise RuntimeError("Colab download failed")
                elif node == "l40s-1":
                    queue.download_file(src, dst)
                else:
                    subprocess.run(["scp", *SSH_BASE_OPTS, f"{node}:{src}", str(dst)],
                                   check=True, timeout=90)

            if node != "colab":
                pull(marker, receipt)
            identity, exit_code, digest = json.loads(receipt.read_text(encoding="utf-8"))
            if identity != attempt or type(exit_code) is not int:
                raise RuntimeError("wrong completion receipt")
            if exit_code != 0 or not digest:
                terminal = True
                raise RuntimeError(f"missing/failed completion receipt (exit={exit_code})")
            pull(rjson, result)
            raw = result.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise RuntimeError("result digest mismatch")
            terminal = True
            payload = json.loads(raw.decode("utf-8"), parse_constant=_invalid_number)
            if not isinstance(payload, (dict, list)) or not payload:
                raise ValueError("empty or invalid result")
            for key in args.require_key:
                if not isinstance(payload, dict) or payload.get(key) is None:
                    raise ValueError(f"missing final field: {key}")
            if args.summarizer:
                summary = args.summarizer(result, max_depth=2)
                print(summary if len(summary.encode("utf-8")) <= 1800 else "Summary exceeds 1800 bytes; see result file")
            result.replace(local)
            status = "completed"
            print(f"REMOTE_JOB_HARVESTED node={node} task={args.task} attempt={attempt} "
                  f"sha256={digest} bytes={len(raw)} local_json={local}")
            return 0
        finally:
            if terminal:
                _gpu_manager_call(["finish", "--task", args.task, "--node", node, "--status", status,
                                   "--note", f"attempt={attempt} wait_rc={rc}"])
                pending.unlink()


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Dispatch a single experiment and verify its result")
    ap.add_argument("--dir", required=True, help="Experiment directory relative to repo (e.g. experiments/nv8_05_...)")
    ap.add_argument("--script", required=True, help="Local Python script to upload and run")
    ap.add_argument("--script-args", default="", help="CLI arguments passed to the remote Python script")
    ap.add_argument("--node", default="auto", help="auto | 4090_first_use | qianlei-2 | 4090-A | 4090-C | 4090-D | l40s-1 | colab")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES index on target node (default 0)")
    ap.add_argument("--task", required=True, help="Unique task name for GPU Manager & queue slot")
    ap.add_argument("--stage", choices=("probe", "confirm"), default="confirm",
                    help="Only the initial probe may start before its results manifest exists")
    ap.add_argument("--remote-dir", default="", help="Parent directory for isolated attempts")
    ap.add_argument("--remote-json", required=True, help="Expected remote output JSON path (or filename under remote-dir)")
    ap.add_argument("--local-json", default="", help="Local destination JSON path (defaults to <dir>/results/<remote-json-name>)")
    ap.add_argument("--vram-mib", type=int, default=6000)
    ap.add_argument("--interval", type=int, default=45)
    ap.add_argument("--max-wait", type=int, default=14400)
    ap.add_argument("--extra-upload", action="append", default=[], help="Additional local files to upload into remote-dir")
    ap.add_argument("--dry-run", action="store_true", help="Run strict preflight and print the plan without SSH")
    ap.add_argument("--summarize", action="store_true", help="Include a short tier1_harness summary (requires NumPy)")
    ap.add_argument("--require-key", action="append", default=[], help="Required final JSON field (repeatable)")
    args = ap.parse_args()

    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote experiment dispatch requires AUTO_RESEARCH_MODE=explore")

    exp_dir = (REPO_ROOT / args.dir).resolve()
    script_path = (REPO_ROOT / args.script).resolve()
    if not script_path.is_file():
        script_path = (exp_dir / args.script).resolve()
    if not exp_dir.is_dir() or not script_path.is_file():
        ap.error(f"missing experiment dir ({exp_dir}) or script ({script_path})")

    if not script_path.is_relative_to(exp_dir):
        ap.error("--script must belong to the preflight directory")
    if args.node == "auto" and args.gpu != "0":
        ap.error("auto mode checks GPU 0 only; use an explicit node for other GPUs")

    _run_preflight_strict(exp_dir, args.stage)

    local = (Path(args.local_json) if args.local_json else exp_dir / "results" / Path(args.remote_json).name).resolve()
    pending = local.with_name(local.name + ".pending")
    if args.dry_run:
        return _dispatch(ap, args, script_path, local, pending, None)

    # The OS releases this short-lived ownership on crash. The durable reservation
    # survives until a matching remote receipt, including between CLI invocations.
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(local)))).hexdigest()
    with (Path(tempfile.gettempdir()) / f"auto-research-{key}.lock").open("a+b") as guard:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"destination busy: {local}", file=sys.stderr)
            return 2
        state = None
        if pending.exists():
            try:
                state = json.loads(pending.read_text(encoding="utf-8"))
                if (not isinstance(state, dict) or state.get("node") not in NODE_PYTHON
                        or not re.fullmatch(r"[0-9a-f]{32}", state.get("attempt", ""))
                        or not {"pid", "job", "request", "rdir", "task"} <= state.keys()
                        or (state["pid"] is not None and (type(state["pid"]) is not int or state["pid"] <= 0))
                        or (state["node"] == "l40s-1" and not re.fullmatch(r"[a-z0-9_]+", state["job"]))):
                    raise ValueError
            except (ValueError, TypeError, OSError):
                print(f"unrecognized reservation: {pending}", file=sys.stderr)
                return 2
        return _dispatch(ap, args, script_path, local, pending, state)


def _dispatch(ap, args, script_path, local, pending, state):
    node = args.node.strip()
    if node == "auto":
        node = state["node"] if state else _select_auto_node()
    if node in BANNED_NODES:
        ap.error(f"node '{node}' is strictly banned by governance rules")
    if node not in NODE_PYTHON:
        ap.error(f"unsupported node '{node}'; expected one of {sorted(NODE_PYTHON)}")

    args.summarizer = None
    if args.summarize:
        from experiments.common.tier1_harness import summarize_result_json
        args.summarizer = summarize_result_json
    if not re.fullmatch(r"\d+", args.gpu) or args.max_wait <= 0:
        ap.error("expected a single GPU index and a positive wait timeout")
    attempt = state["attempt"] if state else uuid.uuid4().hex
    base = args.remote_dir.rstrip("/") or ("/workspace/auto_queue/jobs" if node == "l40s-1" else "/tmp/auto_research")
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", base) or ".." in base.split("/"):
        ap.error("unsafe remote root")
    rdir = f"{base}/{attempt}"
    name = args.remote_json
    if name.startswith("/"):
        if not args.remote_dir or not name.startswith(base + "/"):
            ap.error("absolute --remote-json requires its --remote-dir prefix")
        name = name[len(base) + 1:]
    if not re.fullmatch(r"[A-Za-z0-9_./-]+\.json", name) or name.startswith("/") or ".." in name.split("/"):
        ap.error("expected an output .json under the attempt directory")
    rjson = f"{rdir}/{name}"
    uploads = [script_path, *((REPO_ROOT / path).resolve() for path in args.extra_upload)]
    for common in ("tier1_harness.py", "stage0_3d_runners.py"):
        path = REPO_ROOT / "experiments" / "common" / common
        if path.is_file() and path not in uploads:
            uploads.append(path)
    if (len({src.name for src in uploads}) != len(uploads) or
            any(not src.is_file() or not re.fullmatch(r"[\w.-]+", src.name)
                or src.name in {".done", ".done.tmp", "run.log", name} for src in uploads)
            or local in uploads or local.suffix != ".json"):
        ap.error("missing, duplicate, unsafe or conflicting input/output path")
    files = {src.name: hashlib.sha256(src.read_bytes()).hexdigest() for src in uploads}
    argv = [script_path.name]
    for arg in shlex.split(args.script_args):
        if args.remote_json.startswith("/") and (arg == args.remote_json or arg.endswith("=" + args.remote_json)):
            arg = arg.removesuffix(args.remote_json) + rjson
        argv.append(arg.replace("{out}", rjson))
    call = (attempt, files, argv, name)
    source = inspect.getsource(_remote_run) + f"\n_remote_run(*{call!r})"
    prefix = ["taskset", "-c", "0-11,14-31"] if node == "4090-D" else []
    env = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", "PYTHONUNBUFFERED=1"]
    if node == "l40s-1":
        env.append("PYTHONPATH=/root/gpufree-data/pydeps")
    command = shlex.join([*env, *prefix, NODE_PYTHON[node], "-c", source])
    if args.dry_run:
        print(json.dumps(dict(preflight="PASS_STRICT", stage=args.stage, node=node, task=args.task,
                              remote_cmd=shlex.join([*env, *prefix, NODE_PYTHON[node], "-u", *argv]),
                              remote_dir=rdir, remote_json=rjson,
                              local_json=str(local), uploads=list(files), require_key=args.require_key)))
        return 0

    local.parent.mkdir(parents=True, exist_ok=True)
    inputs = [args.task, args.stage, args.gpu, node, rjson, files, argv, sorted(args.require_key)]
    request = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    try:
        if state is None:
            state = dict(task=args.task, node=node, attempt=attempt, rdir=rdir,
                         request=request, pid=None, job=None)
            _launch(args, state, pending, uploads, command)
        elif (state["request"], state["task"], state["node"], state["rdir"]) != (request, args.task, node, rdir):
            print(f"destination reserved by another request: {pending}", file=sys.stderr)
            return 2
        else:
            print(f"REMOTE_JOB_RESUMED node={node} attempt={attempt}")
        return _harvest(args, state, pending, rjson, local)
    except Exception as exc:
        # A subprocess exception may include the entire command or notebook cell.
        reason = type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc)
        event = "REMOTE_JOB_PENDING" if pending.exists() else "REMOTE_JOB_FAILED"
        print(f"{event} node={node} dir={rdir}: {reason[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
