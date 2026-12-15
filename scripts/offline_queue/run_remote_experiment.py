#!/usr/bin/env python3
r"""Single-Command Zero-Token Remote GPU Experiment Dispatcher & Harvester (`run_remote_experiment.py`).

Compresses 8 separate LLM tool turns into 1 atomic background command:
  1. Local `audit_preflight.py --strict <dir>` gate check (0 ERROR & G5/G6/G8/G14/G34 WARN clean);
  2. Auto-select idle GPU node (or validate requested node against banned-node list);
  3. Upload script (with anti-hang SSH/SCP flags, or via `l40s_exec` / `colab_sync`);
  4. Launch detached `nohup` FP32 job (auto `taskset -c 0-11,14-31` on `4090-D`; atomic slot `P<N>` on `l40s-1`);
  5. Register job PID with local `:8765` GPU Manager (`client.py start`);
  6. Block with 0 LLM tokens via `wait_job_done.py` until completion;
  7. Guaranteed `try...finally` `client.py finish`, atomic pull of result JSON, and `<2KB` `--summarize` output.

Requires `AUTO_RESEARCH_MODE=explore` (even for `--dry-run` unless `--plan-only` is omitted; entry guard exits 2).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(r"C:\Users\33539\Desktop\auto\auto-research")
if not (REPO_ROOT / "scripts").is_dir():
    REPO_ROOT = HERE.parents[1]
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
    """Pick an idle non-banned node from local GPU Manager (:8765) or Colab/L40S fallback."""
    import urllib.request

    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:8765/api/overview", timeout=2.5) as resp:
            ov = json.loads(resp.read().decode("utf-8", "replace"))
        for n in ov.get("nodes", []):
            nid = str(n.get("id") or "")
            if nid in BANNED_NODES or not n.get("online"):
                continue
            gpus = n.get("gpus") or []
            active_recs = n.get("active_records") or []
            if gpus and not active_recs:
                g0 = gpus[0]
                if float(g0.get("memory_used_mib", 99999)) < 2500 and float(g0.get("utilization_gpu", 100)) < 20:
                    return nid
    except Exception:
        pass
    return "l40s-1"


def _gpu_manager_call(args_list: list[str]) -> str:
    if not GPU_MANAGER_CLI.is_file():
        return ""
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    try:
        r = subprocess.run(
            [sys.executable, "-X", "utf8", str(GPU_MANAGER_CLI), *args_list],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=8,
        )
        return (r.stdout + "\n" + r.stderr).strip()
    except Exception as exc:
        return f"GPUMGR_WARN: {exc}"


def _run_preflight_strict(exp_dir: Path) -> None:
    from scripts import audit_preflight as ap

    rep = ap.audit_dir(exp_dir, strict=True)
    failures = rep.errors + [w for w in rep.warns if w.startswith(("[G5]", "[G6]", "[G8]", "[G14]", "[G34]"))]
    if failures:
        raise RuntimeError("PREFLIGHT_BLOCKED: " + "; ".join(failures[:3]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-command zero-token remote GPU experiment runner & harvester")
    ap.add_argument("--dir", required=True, help="Experiment directory relative to repo (e.g. experiments/nv8_05_...)")
    ap.add_argument("--script", required=True, help="Local Python script to upload and run")
    ap.add_argument("--script-args", default="", help="CLI arguments passed to the remote Python script")
    ap.add_argument("--node", default="auto", help="auto | 4090_first_use | qianlei-2 | 4090-A | 4090-C | 4090-D | l40s-1 | colab")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES index on target node (default 0)")
    ap.add_argument("--task", required=True, help="Unique task name for GPU Manager & queue slot")
    ap.add_argument("--remote-dir", default="", help="Remote working directory (defaults to /tmp/auto_research/<task>)")
    ap.add_argument("--remote-json", required=True, help="Expected remote output JSON path (or filename under remote-dir)")
    ap.add_argument("--local-json", default="", help="Local destination JSON path (defaults to <dir>/results/<remote-json-name>)")
    ap.add_argument("--vram-mib", type=int, default=6000)
    ap.add_argument("--interval", type=int, default=45)
    ap.add_argument("--max-wait", type=int, default=14400)
    ap.add_argument("--extra-upload", action="append", default=[], help="Additional local files to upload into remote-dir")
    ap.add_argument("--dry-run", action="store_true", help="Run local strict preflight and print the 7-step atomic plan without SSH")
    args = ap.parse_args()

    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote experiment dispatch requires AUTO_RESEARCH_MODE=explore")

    exp_dir = (REPO_ROOT / args.dir).resolve()
    script_path = Path(args.script)
    if not script_path.is_Absolute() if hasattr(script_path, "is_Absolute") else not script_path.is_absolute():
        script_path = (REPO_ROOT / script_path).resolve()
    if not exp_dir.is_dir() or not script_path.is_file():
        ap.error(f"missing experiment dir ({exp_dir}) or script ({script_path})")

    # Step 1: Mandatory strict preflight before touching any remote GPU
    _run_preflight_strict(exp_dir)

    node = _select_auto_node() if args.node == "auto" else args.node.strip()
    if node in BANNED_NODES:
        ap.error(f"node '{node}' is strictly banned by governance rules")
    if node not in NODE_PYTHON:
        ap.error(f"unsupported node '{node}'; expected one of {sorted(NODE_PYTHON)}")

    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", args.task).strip("_").lower()
    rdir = args.remote_dir.strip() or (f"/workspace/auto_queue/jobs/{slug}" if node == "l40s-1" else f"/tmp/auto_research/{slug}")
    rjson = args.remote_json.strip()
    if not rjson.startswith("/"):
        rjson = f"{rdir}/{rjson}"
    rlog = f"{rdir}/{slug}.log"
    ljson = Path(args.local_json).resolve() if args.local_json else (exp_dir / "results" / Path(rjson).name).resolve()
    ljson.parent.mkdir(parents=True, exist_ok=True)
    llog = ljson.with_suffix(".remote.log")

    py_bin = NODE_PYTHON[node]
    prefix = "taskset -c 0-11,14-31 " if node == "4090-D" else ""
    py_env = f"CUDA_VISIBLE_DEVICES={args.gpu} PYTHONUNBUFFERED=1"
    if node == "l40s-1":
        py_env += " PYTHONPATH=/root/gpufree-data/pydeps"
    remote_exec_cmd = f"{py_env} {prefix}{py_bin} -u {rdir}/{script_path.name} {args.script_args}".strip()

    plan_summary = {
        "preflight": "PASS_STRICT",
        "node": node,
        "task": args.task,
        "remote_dir": rdir,
        "remote_cmd": remote_exec_cmd,
        "remote_json": rjson,
        "local_json": str(ljson),
    }
    if args.dry_run:
        print(json.dumps(plan_summary, ensure_ascii=False, indent=2))
        return 0

    import wait_job_done as wjd
    from experiments.common import tier1_harness as th

    uploads = [script_path] + [
        (Path(u) if Path(u).is_absolute() else (REPO_ROOT / u).resolve())
        for u in args.extra_upload
    ]
    # Always ship tier1_harness.py & stage0_3d_runners.py alongside if present so remote imports work out-of-the-box
    for common_mod in ("tier1_harness.py", "stage0_3d_runners.py"):
        cp = REPO_ROOT / "experiments" / "common" / common_mod
        if cp.is_file() and cp not in uploads:
            uploads.append(cp)

    gm_started = False
    final_status = "failed"
    wait_rc = 1

    try:
        if node == "l40s-1":
            import l40s_exec
            for up in uploads:
                l40s_exec.upload_file(up, f"{rdir}/{up.name}")
            slot_info = wjd.alloc_l40s_slot(slug)
            job_id = slot_info["job_id"]
            pri = slot_info["priority"]
            add_cmd = (
                f"/opt/conda/bin/python /workspace/auto_queue/gpu_queue_runner.py --work_dir /workspace/auto_queue "
                f"add --id {job_id} --name {json.dumps(args.task)} --cmd {json.dumps(remote_exec_cmd)} "
                f"--cwd {rdir} --priority {pri} --replace"
            )
            l40s_exec.run_remote(add_cmd, timeout=45)
            _gpu_manager_call(["start", "--task", args.task, "--node", node, "--gpu", args.gpu, "--project", "auto-research", "--pid", "0", "--vram-mib", str(args.vram_mib), "--log", rlog, "--note", f"slot={slot_info['slot']}"])
            gm_started = True
            wait_rc = wjd.wait_l40s_job(job_id, interval_s=max(30, args.interval), max_wait_s=args.max_wait)
            l40s_exec.download_file(rjson, ljson)

        elif node == "colab":
            import colab_sync
            for up in uploads:
                colab_sync.cmd_upload(argparse.Namespace(local_path=str(up), remote_path=f"{rdir}/{up.name}"))
            launch_py = (
                "import subprocess\n"
                f"log_f = open({rlog!r}, 'wb')\n"
                f"p = subprocess.Popen(['bash', '-lc', {remote_exec_cmd!r}], cwd={rdir!r}, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print('REMOTE_PID=' + str(p.pid))\n"
            )
            out_c = colab_sync.run_cell0(launch_py, timeout_s=60)
            m_pid = re.search(r"REMOTE_PID=(\d+)", out_c)
            if not m_pid:
                raise RuntimeError(f"Colab launch failed to return PID: {out_c[:300]}")
            rpid = int(m_pid.group(1))
            _gpu_manager_call(["start", "--task", args.task, "--node", "colab", "--gpu", "0", "--project", "auto-research", "--pid", str(rpid), "--vram-mib", str(args.vram_mib), "--log", rlog, "--note", "colab_bg"])
            gm_started = True
            wait_rc = wjd.wait_colab_job(rpid, rjson, rlog, str(ljson), str(llog), max(25, args.interval), 180, args.max_wait)

        else:
            # Direct SSH GPU host
            subprocess.run(["ssh", "-n", *SSH_BASE_OPTS, node, f"mkdir -p {rdir}"], check=True, capture_output=True, timeout=20)
            subprocess.run(["scp", *SSH_BASE_OPTS, *[str(u) for u in uploads], f"{node}:{rdir}/"], check=True, capture_output=True, timeout=120)
            launch_sh = f"cd {rdir} && rm -f {rjson} && nohup bash -lc {json.dumps(remote_exec_cmd)} > {rlog} 2>&1 < /dev/null & echo REMOTE_PID=$!"
            r_ssh = subprocess.run(["ssh", "-n", *SSH_BASE_OPTS, node, launch_sh], check=True, capture_output=True, text=True, encoding="utf-8", timeout=25)
            m_pid = re.search(r"REMOTE_PID=(\d+)", r_ssh.stdout)
            if not m_pid:
                raise RuntimeError(f"SSH launch failed to return PID: {r_ssh.stdout} {r_ssh.stderr}")
            rpid = int(m_pid.group(1))
            _gpu_manager_call(["start", "--task", args.task, "--node", node, "--gpu", args.gpu, "--project", "auto-research", "--pid", str(rpid), "--vram-mib", str(args.vram_mib), "--log", rlog, "--note", f"pid={rpid}"])
            gm_started = True
            wait_rc = wjd.wait_ssh_job(node, rpid, rjson, rlog, max(20, args.interval), args.max_wait)
            tmp_ljson = ljson.with_name(f"{ljson.name}.tmp.{os.getpid()}")
            scp_pull = subprocess.run(["scp", *SSH_BASE_OPTS, f"{node}:{rjson}", str(tmp_ljson)], capture_output=True, text=True, timeout=60)
            if scp_pull.returncode == 0 and tmp_ljson.is_file():
                os.replace(tmp_ljson, ljson)
            else:
                tmp_ljson.unlink(missing_ok=True)

        if wait_rc == 0 and ljson.is_file():
            final_status = "completed"
    finally:
        if gm_started:
            _gpu_manager_call(["finish", "--task", args.task, "--node", node, "--status", final_status, "--note", f"wait_rc={wait_rc} json={ljson.is_file()}"])

    if not ljson.is_file():
        print(f"REMOTE_JOB_FAILED_NO_JSON node={node} task={args.task} wait_rc={wait_rc}", file=sys.stderr)
        return wait_rc or 1

    print(f"REMOTE_JOB_HARVESTED node={node} task={args.task} local_json={ljson}")
    print(th.summarize_result_json(ljson, max_depth=3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
