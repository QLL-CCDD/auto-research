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

BANNED_NODES = {
    "4090_first_use", "qianlei", "qianlei-1", "qianlei-2", "5090_westc", "5090_westd",
    "4090_youxian1", "4090_youxian2", "westd", "westd:48571", "featurize-3", "local",
}
NODE_PYTHON = {
    "4090-A": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-B": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-C": "/home/zhaobo/a2r-environments/envs/train-3de9461f2664/bin/python",
    "4090-D": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-E": "/home/bozhao/a2r-e10/py311/bin/python",
    "5090-A": "/home/zyl5090/a2r-e10/py311/bin/python",
    "l40s-1": "/opt/conda/bin/python",
    "colab": "python3",
}
NODE_PYTHONPATH = {
    "4090-A": "/home/zhaobo/wave_mt50_sota/pydeps",
    "4090-B": "/home/zhaobo/wave_mt50_sota/pydeps",
    "4090-C": "/home/zhaobo/nv3_work/pydeps:/home/zhaobo/flipcup-progress-20261105/pydeps",
    "4090-D": "/home/zhaobo/wave_mt50_sota/pydeps:/home/zhaobo/nv4_pydeps_sg",
    "l40s-1": "/root/gpufree-data/pydeps:/root/gpufree-data/pydeps_mw",
}
NODE_EXTRA_ENV: dict[str, tuple[str, ...]] = {
    "4090-B": ("http_proxy=", "https_proxy=", "HTTP_PROXY=", "HTTPS_PROXY="),
    "5090-A": ("VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json",),
}
G1_REMOTE_NODES: dict[str, tuple[str, list[str]]] = {
    "boden-4090d": ("boden-4090d", []),
    "colab-g1": ("L4", ["G4", "T4"]),
    "colab-g4": ("G4", ["L4", "T4"]),
    "colab-l4": ("L4", ["G4", "T4"]),
    "colab-t4": ("T4", []),
}
G1_REMOTE_ORIGIN = "origin"
# Personal concurrency quota on shared 8-GPU boden-4090d host is strictly capped at 3 cards.
BODEN_MAX_CONCURRENT = 3
COLAB_GRABBER_CLI = Path(r"C:\Users\33539\Desktop\auto\colab-grabber\colab_grabber.py")
SSH_BASE_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=2",
]
GPU_MANAGER_CLI = Path(r"C:\Users\33539\gpu-manager\client.py")


def _probe_l40s_counts() -> tuple[int, int] | None:
    """(running, pending) from a fresh, untruncated `status` of the l40s-1 queue (wait_job_done.l40s_live_counts).

    None when the queue cannot be read or its daemon is not running (queued work would never start). Routing must not use
    the watcher's 75 s cached `status | tail -n 25`: back-to-back dispatches all saw the same stale "nothing pending",
    and active jobs listed above 25 finished ones were cut off.
    """
    try:
        import wait_job_done as watcher
        live = watcher.l40s_live_counts()
    except Exception:
        return None
    if live is None:
        return None
    if not live["daemon_alive"]:
        if live["daemon_pid"].isdigit():
            print("L40S_DAEMON_DOWN: l40s-1 records a daemon PID that is not a running gpu_queue_runner daemon; "
                  "auto skips l40s-1 until the daemon is restarted", file=sys.stderr)
        return None
    return live["running"], live["pending"]


def _select_auto_node() -> str:
    """Pick a node for --node auto (钱磊, 2026-12-16): keep l40s-1 fed first, then an idle office-browser Colab,
    then boden-4090d (< 3 in flight), then platform Colab.

    l40s-1 is chosen while its queue has nothing pending, so it never runs dry. That is a routing target, not a lock:
    dispatches that read the queue before either one is added can both land there. Other office SSH GPUs (lab 4090s)
    are used only with an explicit --node.
    """
    l40s = _probe_l40s_counts()
    if l40s is not None and l40s[1] == 0:
        return "l40s-1"

    if COLAB_GRABBER_CLI.is_file():
        try:
            r_cb = subprocess.run(
                [sys.executable, "-X", "utf8", str(COLAB_GRABBER_CLI), "--daemon-status"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=4,
            )
            if r_cb.returncode == 0:
                cb = json.loads(r_cb.stdout)
                if cb.get("cdp_online") and cb.get("schedulable_idle") and not cb.get("active_background_job"):
                    return "colab"
        except Exception:
            pass

    try:
        import colab_remote as g1
        st = g1.query_remote_status(REPO_ROOT, G1_REMOTE_ORIGIN, timeout=10, inspect_in_flight=True)
        if int(st.get("boden_in_flight_count", 999)) < BODEN_MAX_CONCURRENT:
            return "boden-4090d"
        # Platform Colab has no per-user cap: the executor opens a VM only for a dispatched job and queues it otherwise.
        return "colab-g1"
    except Exception:
        pass

    raise RuntimeError("no verified idle node; specify --node for a managed queue")


def _gpu_manager_call(args_list: list[str]) -> tuple[bool, str, str]:
    if not GPU_MANAGER_CLI.is_file():
        return False, "", "GPU Manager client unavailable"
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    try:
        r = subprocess.run(
            [sys.executable, "-X", "utf8", str(GPU_MANAGER_CLI), *args_list],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=8,
        )
        if r.returncode:
            print(f"GPU_MANAGER_WARN {args_list[0]} rc={r.returncode}", file=sys.stderr)
            return False, r.stdout.strip(), r.stderr.strip()
        return True, r.stdout.strip(), r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"GPU_MANAGER_WARN {args_list[0]} {type(exc).__name__}", file=sys.stderr)
        return False, "", f"{type(exc).__name__}: {exc}"


def _load_audit_preflight():
    """Prefer co-deployed offline-queue/audit_preflight.py before falling back to repo scripts/."""
    if (HERE / "audit_preflight.py").is_file():
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import audit_preflight as ap
        return ap
    from scripts import audit_preflight as ap
    return ap


def _run_preflight_strict(exp_dir: Path, stage: str = "confirm") -> None:
    import inspect

    ap = _load_audit_preflight()
    orig_root = getattr(ap, "ROOT", None)
    try:
        if orig_root is not None:
            ap.ROOT = REPO_ROOT
        sig = inspect.signature(ap.audit_dir)
        if "stage" in sig.parameters:
            rep = ap.audit_dir(exp_dir, strict=True, stage=stage)
        else:
            rep = ap.audit_dir(exp_dir, strict=True)
            if stage == "probe" and not (exp_dir / "audit_manifest.json").exists():
                rep.errors = [e for e in rep.errors if not (e.startswith("[G24]") and "audit_manifest.json" in e)]
    finally:
        if orig_root is not None:
            ap.ROOT = orig_root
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


def _reserve(args, state, pending, log):
    """Register once before publishing a job. Keep the manager ID across reconnects."""
    ok, output, err = _gpu_manager_call([
        "start", "--task", args.task, "--node", state["node"], "--gpu", args.gpu,
        "--project", "auto-research", "--pid", "0", "--vram-mib", str(args.vram_mib),
        "--log", log, "--note", f"attempt={state['attempt']} job={state.get('job')} state=reserving",
    ])
    if ok:
        try:
            rid = json.loads(output)["record"]["id"]
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("GPU_MANAGER_REGISTER_FAILED: missing record id, check manager before retry")
        state.update(manager_id=rid, registration_state="reserved")
    elif getattr(args, "allow_unregistered", False):
        state["registration_state"] = "unregistered_override"
    else:
        raise RuntimeError(f"GPU_MANAGER_REGISTER_FAILED: refusing untracked launch on {state['node']}: {err or output}")

    try:
        with pending.open("x", encoding="utf-8") as handle:
            json.dump(state, handle)
    except Exception:
        _finish_registration(state, "failed", "cannot persist reservation before launch")
        raise


def _finish_registration(state, status, note):
    if state.get("registration_state") == "unregistered_override":
        return
    # Reservations written by older runners only stored task and node.
    target = (["--id", state["manager_id"]] if state.get("manager_id") else
              ["--task", state["task"], "--node", state["node"]])
    ok, _, _ = _gpu_manager_call(["finish", *target, "--status", status, "--note", note])
    if not ok:
        print(f"GPU_MANAGER_FINISH_FAILED attempt={state['attempt']} target={target}", file=sys.stderr)


def _l40s_effective_resource(args) -> str:
    resource = getattr(args, "l40s_resource", "auto")
    if resource == "auto" and getattr(args, "share_ok", False) and 0 < args.vram_mib <= 4096:
        return "light"
    return resource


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
        # gpu_queue_runner.py refuses `add` outside explore mode; the login shell on l40s does not inherit ours.
        resource = _l40s_effective_resource(args)
        state["l40s_resource"] = resource
        add = shlex.join(["env", "AUTO_RESEARCH_MODE=explore", NODE_PYTHON[node], "/workspace/auto_queue/gpu_queue_runner.py",
                          "--work_dir", "/workspace/auto_queue", "add", "--id", job,
                          "--name", args.task, "--cmd", command, "--cwd", rdir,
                          "--priority", str(slot["priority"]), "--resource", resource])
    else:
        ssh = ["ssh", "-n", *SSH_BASE_OPTS, node]
        subprocess.run([*ssh, f"mkdir -p {rdir}"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True, timeout=20)
        subprocess.run(["scp", *SSH_BASE_OPTS, *map(str, uploads), f"{node}:{rdir}/"],
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       check=True, timeout=120)

    _reserve(args, state, pending, rlog)
    # A lost response can follow a successful launch. Keep the same marker and never launch twice.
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
            if state.get("manager_id"):
                state["registration_state"] = "registered"
            tmp = pending.with_suffix(".pending.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(pending)
            return
        else:
            launch = f"cd {rdir} || exit 1; nohup bash -c {shlex.quote(command)} >run.log 2>&1 </dev/null & echo REMOTE_PID=$!"
            out = subprocess.run([*ssh, launch], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True, capture_output=True, text=True,
                                 timeout=25).stdout
        match = re.fullmatch(r"REMOTE_PID=([1-9]\d*)", out.strip())
        if not match:
            raise RuntimeError("missing remote PID")
        state["pid"] = int(match.group(1))
        if state.get("manager_id"):
            upd_ok, _, _ = _gpu_manager_call([
                "update", "--id", state["manager_id"], "--pid", str(state["pid"]),
                "--note", f"attempt={state['attempt']} state=running",
            ])
            state["registration_state"] = "registered" if upd_ok else "uncertain"
        tmp = pending.with_suffix(".pending.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(pending)
    except Exception:
        if state.get("manager_id"):
            state["registration_state"] = "uncertain"
        try:
            tmp = pending.with_suffix(".pending.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(pending)
        except OSError:
            pass
        raise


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
            l40s_terminal_failed = False
            if node == "colab":
                log = local.with_name(f"{local.name}.{attempt}.log")
                rc = watcher.wait_colab_job(pid, marker, rlog, str(receipt), str(log),
                                           interval, 180, args.max_wait, log_tail_bytes=8192)
            elif node == "l40s-1":
                rc = watcher.wait_l40s_job(job, max(30, interval), args.max_wait)
                if rc == 4:
                    l40s_terminal_failed = True
                    rc = 0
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
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                   check=True, timeout=90)

            if node != "colab":
                try:
                    pull(marker, receipt)
                except FileNotFoundError:
                    if l40s_terminal_failed:
                        terminal = True
                        raise RuntimeError(
                            f"l40s-1 job terminally failed before writing .done "
                            f"(job={job}, log=/workspace/auto_queue/logs/{job}.log)"
                        )
                    raise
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
                _finish_registration(state, status, f"attempt={attempt} wait_rc={rc}")
                pending.unlink()
                if status != "completed":
                    print(f"REMOTE_JOB_TERMINAL_RELEASED node={node} attempt={attempt} status={status}",
                          file=sys.stderr)


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def _build_g1_run_cmd(script_rel: str, script_args: list[str], out_rel: str) -> str:
    py_body = (
        "import os, pathlib, subprocess, sys; "
        f"out = str(pathlib.Path(os.environ['OUT_DIR']) / {out_rel!r}); "
        "pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True); "
        f"argv = [{script_rel!r}, *{script_args!r}]; "
        "argv = [a.replace('{out}', out) for a in argv]; "
        "sep = os.pathsep; "
        "pp = f'.{sep}experiments/common' + (sep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''); "
        "env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH=pp); "
        "sys.exit(subprocess.call([sys.executable, '-u', *argv], env=env))"
    )
    return f"python3 -u -c {shlex.quote(py_body)}"


def _run_g1_remote(args, node: str, exp_dir: Path, script_path: Path, uploads: list[Path],
                   explicit_extra: list[Path], script_args: list[str], out_rel: str, local: Path, pending: Path,
                   state: dict | None, attempt: str, request: str) -> int:
    import colab_remote as g1

    gpu_tier, fallbacks = G1_REMOTE_NODES[node]
    remote_env = (getattr(args, "remote_env", "") or "").strip() or ("sim311" if gpu_tier == "boden-4090d" else "")
    exp_rel = exp_dir.relative_to(REPO_ROOT).as_posix()
    script_rel = script_path.relative_to(REPO_ROOT).as_posix()
    run_cmd = _build_g1_run_cmd(script_rel, script_args, out_rel)
    timeout_min = max(5, (int(args.max_wait) + 59) // 60)

    if args.dry_run:
        files = {src.name: hashlib.sha256(src.read_bytes()).hexdigest() for src in uploads}
        print(json.dumps(dict(
            preflight="PASS_STRICT", stage=args.stage, node=node, task=args.task,
            gpu=gpu_tier, gpu_fallback=fallbacks, env=remote_env, remote_cmd=run_cmd,
            remote_dir=f"colab_bridge/{args.task}", remote_json=out_rel,
            local_json=str(local), uploads=list(files), require_key=args.require_key,
        )))
        return 0

    local.parent.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", args.task).strip("_")[:36] or "job"
    job_id = state["job"] if state else f"{slug}_{attempt[:12]}"
    rdir = f"colab_bridge/{job_id}"

    setup_cmd = getattr(args, "setup_cmd", "") or ""
    share_ok = bool(getattr(args, "share_ok", False))

    def inputs_changed() -> bool:
        """A harvest must answer the inputs that were dispatched (checked on resume and again before harvest).
        A reservation that did not record them cannot be checked and is left for a person."""
        if not all(k in state for k in ("source_sha", "env", "setup", "script")):
            changed = ["reservation-without-recorded-inputs"]
        else:
            changed = [k for k, now in (("env", remote_env), ("setup", setup_cmd), ("script", script_rel))
                       if state[k] != now]
            # A packed run is not an exclusive one (timing results differ): the flag is part of the job. Older
            # reservations never set it, so they count as exclusive.
            if bool(state.get("share_ok", False)) != share_ok:
                changed.append("share_ok")
            g1._git(REPO_ROOT, ["fetch", "--no-tags", G1_REMOTE_ORIGIN,
                                f"+refs/heads/colab-jobs/{job_id}:refs/colab_remote/jobs/{job_id}"],
                    remote_op=True, check=False)
            changed += g1.snapshot_drift(REPO_ROOT, state["source_sha"], exp_rel,
                                         [e.relative_to(REPO_ROOT).as_posix() for e in explicit_extra])
        if changed:
            print(f"REMOTE_JOB_INPUT_CHANGED job_id={job_id} changed={','.join(changed[:5])}: the dispatched job is "
                  f"kept; restore the inputs to resume, or cancel it (colab_remote.py cancel --job-id {job_id}) "
                  f"and remove {pending} before dispatching again", file=sys.stderr)
        return bool(changed)

    if state is not None:
        if (state["request"], state["task"], state["node"], state["rdir"]) != (request, args.task, node, rdir):
            print(f"destination reserved by another request: {pending}", file=sys.stderr)
            return 2
        if inputs_changed():
            return 2
        print(f"REMOTE_JOB_RESUMED node={node} attempt={attempt} job_id={job_id}")
    else:
        source_sha = g1.stage_experiment_snapshot(
            REPO_ROOT, G1_REMOTE_ORIGIN, exp_dir, exp_rel, job_id, extra_files=explicit_extra, push_if_needed=True
        )
        ns = argparse.Namespace(
            gpu=gpu_tier, gpu_fallback=list(fallbacks), timeout_min=timeout_min,
            required_env=[], env=remote_env, setup_cmd=setup_cmd,
            smoke_cmd="nvidia-smi -L", run_cmd=run_cmd,
            artifact=[out_rel], done_file=out_rel, require_key=list(args.require_key),
            done_criteria="", share_ok=share_ok,
        )
        payload = g1._build_job_payload(ns, job_id, source_sha, exp_rel)
        job_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        commit_sha = g1._commit_single_added_file(
            REPO_ROOT,
            parent_sha=source_sha,
            rel_posix_path=f"colab_bridge/jobs/{job_id}/job.json",
            content_bytes=job_bytes,
            message=f"chore(colab-job): dispatch {job_id}",
        )
        state = dict(task=args.task, node=node, attempt=attempt, rdir=rdir, request=request, pid=None, job=job_id,
                     source_sha=source_sha, env=remote_env, setup=setup_cmd, script=script_rel, share_ok=share_ok)
        _reserve(args, state, pending, f"colab-results/{job_id}")
        g1._git(REPO_ROOT, ["push", G1_REMOTE_ORIGIN, f"{commit_sha}:refs/heads/colab-jobs/{job_id}"], remote_op=True)

    # Reconcile interrupted push if reservation existed before branch landed on remote
    chk_ls = g1._git(REPO_ROOT, ["ls-remote", G1_REMOTE_ORIGIN, f"refs/heads/colab-jobs/{job_id}"], remote_op=True, check=False)
    if chk_ls.returncode == 0 and not chk_ls.stdout.strip():
        raise RuntimeError(f"pending reservation {job_id} missing colab-jobs/{job_id} on remote; inspect before removing {pending}")

    terminal = False
    fin_status = "failed"
    poll_sec = float(min(60, max(1, int(args.interval))))
    wait_rc = g1.cmd_wait(argparse.Namespace(
        repo=REPO_ROOT, remote=G1_REMOTE_ORIGIN, job_id=job_id,
        timeout_sec=float(args.max_wait), poll_sec=poll_sec,
    ))
    try:
        if wait_rc:
            print(f"REMOTE_WAIT_FAILED attempt={attempt} wait_rc={wait_rc} job_id={job_id}", file=sys.stderr)
            return wait_rc
        if inputs_changed():  # edited while the job ran: keep the reservation, harvest nothing
            return 2

        try:
            info = g1.collect_job(REPO_ROOT, G1_REMOTE_ORIGIN, job_id, dest_overrides={out_rel: local},
                                  expected_source_sha=state.get("source_sha", ""))
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            # Result branch landed on remote, so terminal outcome is known unless fetch itself failed
            msg = str(exc)
            if "not found on remote" not in msg and "git fetch" not in msg:
                terminal = True
            raise

        terminal = True
        raw = info["artifacts_bytes"][out_rel]
        digest = hashlib.sha256(raw).hexdigest()
        if args.summarizer:
            summary = args.summarizer(local, max_depth=2)
            print(summary if len(summary.encode("utf-8")) <= 1800 else "Summary exceeds 1800 bytes; see result file")
        fin_status = "completed"
        print(f"REMOTE_JOB_HARVESTED node={node} task={args.task} attempt={attempt} "
              f"job_id={job_id} sha256={digest} bytes={len(raw)} local_json={local}")
        return 0
    finally:
        if terminal and pending.exists():
            _finish_registration(state, fin_status, f"job_id={job_id} attempt={attempt} wait_rc={wait_rc}")
            pending.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Dispatch a single experiment and verify its result")
    ap.add_argument("--dir", required=True, help="Experiment directory relative to repo (e.g. experiments/nv8_05_...)")
    ap.add_argument("--script", required=True, help="Local Python script to upload and run")
    ap.add_argument("--script-args", default="", help="CLI arguments passed to the remote Python script")
    ap.add_argument("--node", default="auto", help="auto | " + " | ".join(sorted({*NODE_PYTHON, *G1_REMOTE_NODES})))
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES index on target node (default 0)")
    ap.add_argument("--task", required=True, help="Unique task name for GPU Manager & queue slot")
    ap.add_argument("--stage", choices=("probe", "tier1", "confirm"), default="confirm",
                    help="Only the initial probe may start before its results manifest exists")
    ap.add_argument("--resume-attempt", help="Only collect this existing attempt; never launch new work")
    ap.add_argument("--allow-unregistered", action="store_true",
                    help="Debug override: allow launching even if GPU Manager pre-registration fails")
    ap.add_argument("--remote-dir", default="", help="Parent directory for isolated attempts")
    ap.add_argument("--remote-json", required=True, help="Expected remote output JSON path (or filename under remote-dir)")
    ap.add_argument("--local-json", default="", help="Local destination JSON path (defaults to <dir>/results/<remote-json-name>)")
    ap.add_argument("--vram-mib", type=int, default=6000)
    ap.add_argument("--interval", type=int, default=45)
    ap.add_argument("--max-wait", type=int, default=14400)
    ap.add_argument("--extra-upload", action="append", default=[], help="Additional local files to upload into remote-dir")
    ap.add_argument("--remote-env", default="", help="Optional shared venv name on remote g1 nodes (boden-4090d defaults to 'sim311')")
    ap.add_argument("--setup-cmd", default="", help="Optional setup shell command for remote g1 nodes (boden-4090d / colab-g1)")
    ap.add_argument("--l40s-resource", choices=("auto", "cpu", "exclusive"), default="auto",
                    help="L40S only: cpu for verified CPU-only jobs, exclusive for timing, auto otherwise")
    ap.add_argument("--share-ok", action="store_true",
                    help="g1 nodes: the executor may pack this job with others on one GPU (ordinary training only; "
                         "never for wall-clock/FPS/latency measurements). Default: exclusive GPU")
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
                if (not isinstance(state, dict) or (state.get("node") not in NODE_PYTHON and state.get("node") not in G1_REMOTE_NODES)
                        or not re.fullmatch(r"[0-9a-f]{32}", state.get("attempt", ""))
                        or not {"pid", "job", "request", "rdir", "task"} <= state.keys()
                        or (state["pid"] is not None and (type(state["pid"]) is not int or state["pid"] <= 0))
                        or (state["node"] == "l40s-1" and not re.fullmatch(r"[a-z0-9_]+", state["job"] or ""))
                        or (state["node"] in G1_REMOTE_NODES and not re.fullmatch(r"[A-Za-z0-9_-]+", state["job"] or ""))):
                    raise ValueError
            except (ValueError, TypeError, OSError):
                print(f"unrecognized reservation: {pending}", file=sys.stderr)
                return 2
        if args.resume_attempt and (not state or state["attempt"] != args.resume_attempt):
            print(f"remote reservation missing or changed: {pending}", file=sys.stderr)
            return 2
        return _dispatch(ap, args, script_path, local, pending, state)


def _dispatch(ap, args, script_path, local, pending, state):
    node = args.node.strip()
    if node == "auto":
        node = state["node"] if state else _select_auto_node()
    if node in BANNED_NODES:
        ap.error(f"node '{node}' is strictly banned by governance rules")
    if node not in NODE_PYTHON and node not in G1_REMOTE_NODES:
        ap.error(f"unsupported node '{node}'; expected one of {sorted({*NODE_PYTHON, *G1_REMOTE_NODES})}")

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
    explicit_extra = [(REPO_ROOT / path).resolve() for path in args.extra_upload]
    uploads = [script_path, *explicit_extra]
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
    if node in G1_REMOTE_NODES:
        exp_dir = (REPO_ROOT / args.dir).resolve()
        if not exp_dir.is_relative_to(REPO_ROOT) or any(not u.is_relative_to(REPO_ROOT) for u in uploads):
            ap.error(f"node '{node}' requires --dir and uploads to reside inside {REPO_ROOT}")
        g1_args: list[str] = []
        for arg in shlex.split(args.script_args):
            if args.remote_json.startswith("/") and (arg == args.remote_json or arg.endswith("=" + args.remote_json)):
                arg = arg.removesuffix(args.remote_json) + "{out}"
            g1_args.append(arg)
        inputs = [args.task, args.stage, args.gpu, node, name, files, g1_args, sorted(args.require_key)]
        request = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        try:
            return _run_g1_remote(args, node, exp_dir, script_path, uploads, explicit_extra, g1_args, name, local, pending, state, attempt, request)
        except Exception as exc:
            reason = type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc)
            event = "REMOTE_JOB_PENDING" if pending.exists() else "REMOTE_JOB_FAILED"
            print(f"{event} node={node} task={args.task}: {reason[:300]}", file=sys.stderr)
            return 1

    argv = [script_path.name]
    for arg in shlex.split(args.script_args):
        if args.remote_json.startswith("/") and (arg == args.remote_json or arg.endswith("=" + args.remote_json)):
            arg = arg.removesuffix(args.remote_json) + rjson
        argv.append(arg.replace("{out}", rjson))
    call = (attempt, files, argv, name)
    source = inspect.getsource(_remote_run) + f"\n_remote_run(*{call!r})"
    prefix = ["taskset", "-c", "0-11,14-31"] if node == "4090-D" else []
    env = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", "PYTHONUNBUFFERED=1", *NODE_EXTRA_ENV.get(node, ())]
    if node in NODE_PYTHONPATH:
        env.append(f"PYTHONPATH={NODE_PYTHONPATH[node]}")
    if node == "l40s-1" and state is None and not args.dry_run:
        counts = _probe_l40s_counts()
        if counts is not None and counts[1] >= 1:
            print(
                f"L40S_CONGESTION_NOTICE running={counts[0]} pending={counts[1]}: "
                "prefer `--node auto`, which sends work to boden-4090d or platform Colab while l40s-1 has a backlog",
                file=sys.stderr,
            )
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
            if node == "l40s-1":
                state["l40s_resource"] = _l40s_effective_resource(args)
            _launch(args, state, pending, uploads, command)
        elif (state["request"], state["task"], state["node"], state["rdir"]) != (request, args.task, node, rdir):
            print(f"destination reserved by another request: {pending}", file=sys.stderr)
            return 2
        elif node == "l40s-1":
            req_res = _l40s_effective_resource(args)
            prev_res = state.get("l40s_resource")
            if (req_res == "exclusive" and prev_res != "exclusive") or (prev_res is not None and prev_res != req_res):
                print(
                    f"destination L40S resource mode mismatch (requested={req_res}, reserved={prev_res or 'unproven'}): {pending}",
                    file=sys.stderr,
                )
                return 2
            print(f"REMOTE_JOB_RESUMED node={node} attempt={attempt}")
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
