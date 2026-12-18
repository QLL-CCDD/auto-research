#!/usr/bin/env python3
"""统一用卡任务队列（钱磊 2026-12-18）。说明见 docs/GPU_QUEUE.md。

- 方向调研子对话：凡要用卡的实验都 `submit` 入队，不再自己挑卡；入队后挂 `wait --id` 零 token 等结果。
- 分发器 `dispatch`：零 token，由计划任务 AutoResearch-GPUQ-Dispatcher 每分钟跑一轮（gpuq_tick.pyw），按优先级把任务派到空卡（L40S → 空闲实验室 4090 → 空闲 5090 →
  本机 Colab / boden / 平台 Colab），每个任务起一个独立 runner 进程执行一次 run_remote_experiment.py。
- 仓库管理（总监控）：`list` 看队列，`prio` 调序，`cancel` 取消，`move` 改派，`retry` 重试。

一个任务就是一次 run_remote_experiment.py 调用（同一对比的全部臂放在同一个脚本里跑，满足 G12）；上传、等待、
收果、GPU 管理台登记仍由 run_remote_experiment.py 完成，本文件只管排队、选卡、拉起和自愈。
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
_ENV_Q = os.environ.get("AUTO_RESEARCH_QUEUE_DIR", "").strip()
if _ENV_Q:
    QUEUE_DIR = Path(_ENV_Q).resolve()
else:
    _SHARED = Path(r"C:\Users\33539\Desktop\auto\offline-queue")
    QUEUE_DIR = _SHARED if _SHARED.is_dir() else HERE
REPO_ROOT = HERE.parents[1].resolve() if (HERE.parents[1] / "scripts/audit_preflight.py").is_file() else HERE.parent / "auto-research"
RRE = HERE / "run_remote_experiment.py"

STORE = "gpu_tasks.json"
LOCK = "gpu_tasks.lock"
HEARTBEAT = "gpu_dispatcher.json"
DISPATCH_LOCK = "gpu_dispatcher.lock"
CONFIG = "gpu_queue_config.json"
LOG_DIR = "gpu_task_logs"
TERMINAL = ("done", "failed", "cancelled")
GPU_MANAGER_URL = "http://127.0.0.1:8765/api/overview"
G1_NODES = ("boden-4090d", "colab-g1", "colab-g4", "colab-l4", "colab-t4")
BANNED = {"4090_youxian1", "4090_youxian2", "westd", "westd:48571", "featurize-3", "local"}

DEFAULT_CONFIG = {
    # auto 选卡顺序。"remote" 代表 run_remote_experiment 的远端兜底（本机 Colab → boden(<3) → 平台 Colab）。
    # 实验室 4090 和 5090 只在「空闲」时用：无登记任务、利用率与显存占用都低于阈值。要给 a2r 留卡就把节点从这里删掉。
    "order": ["l40s-1", "4090-A", "4090-C", "4090-D", "4090-B", "4090-E", "5090-A",
              "4090_first_use", "qianlei-2", "remote"],
    "idle_util_pct": 15,
    "idle_used_mib": 2500,
    "share_max_tasks": 2,        # 同卡合跑上限（仅双方都 share_ok）
    "share_max_util_pct": 60,
    "l40s_settle_s": 180,         # 刚派到 L40S 的单在其队列里出现前，不再往 L40S 派
    "boden_max": 3,
    "max_attempts": 3,            # 远端仍在跑 / runner 掉线时自动续收的次数
    "runner_stale_s": 600,        # runner 心跳超过这么久没更新视为掉线
    "dispatcher_stale_s": 300,
    "probe_versions_max": 2,     # 同题 Stage-0 正式版本上限（不同 --task），超出要 --override（idea 总管放行）
    # 节点已核实的包（2026-12-16 RCA 校准矩阵）。submit --needs 的包必须都在列表里才会派到该节点；
    # 未列出的节点视为未核实，只接不带 --needs 的任务。
    "capabilities": {
        "4090_first_use": ["torch", "mujoco", "gymnasium", "robosuite", "robomimic", "metaworld"],
        "qianlei-2": ["torch", "mujoco", "gymnasium", "robosuite", "robomimic", "metaworld"],
        "l40s-1": ["torch", "mujoco", "gymnasium", "robosuite", "robomimic", "metaworld"],
        "4090-A": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-B": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-C": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-D": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-E": ["torch", "gymnasium"],
        "5090-A": ["torch", "gymnasium"],
    },
}


# ---------------------------------------------------------------- store

def _now() -> float:
    return time.time()


def _iso(ts: float | None) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(ts)) if ts else "-"


@contextmanager
def _file_lock(path: Path, timeout: float = 30.0, blocking: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    t0 = _now()
    got = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = True
                break
            except OSError:
                if not blocking or _now() - t0 > timeout:
                    break
                time.sleep(0.2)
        yield got
    finally:
        if got:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh, fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _read_json(path: Path, default):
    for i in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return default
        except PermissionError:  # Windows: a reader/AV scanner briefly holds the file
            time.sleep(0.05 * (i + 1))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise SystemExit(f"GPUQ_STORE_CORRUPT {path}")
    raise SystemExit(f"GPUQ_STORE_LOCKED {path}")


def _atomic_write(path: Path, obj) -> None:
    """No-BOM UTF-8; os.replace retried, since a WinError 5 on replace paused whole lanes before (12-17)."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (1 + i % 6))
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"cannot replace {path}")


def _empty() -> dict:
    return {"version": 1, "next": 1, "tasks": []}


def load() -> dict:
    d = _read_json(QUEUE_DIR / STORE, None)
    return d if isinstance(d, dict) and isinstance(d.get("tasks"), list) else _empty()


def mutate(fn):
    with _file_lock(QUEUE_DIR / LOCK) as got:
        if not got:
            raise SystemExit("GPUQ_LOCK_TIMEOUT")
        d = load()
        out = fn(d)
        _atomic_write(QUEUE_DIR / STORE, d)
        return out


def config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    user = _read_json(QUEUE_DIR / CONFIG, {})
    if isinstance(user, dict):
        cfg.update({k: v for k, v in user.items() if k in DEFAULT_CONFIG})
    return cfg


def _find(d: dict, tid: str) -> dict:
    for t in d["tasks"]:
        if t["id"] == tid:
            return t
    raise SystemExit(f"GPUQ_NO_SUCH_TASK {tid}")


# ---------------------------------------------------------------- argv helpers

def _opt(argv: list[str], name: str) -> str | None:
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def _local_json(argv: list[str]) -> Path | None:
    lj, rj, dr = _opt(argv, "--local-json"), _opt(argv, "--remote-json"), _opt(argv, "--dir")
    if lj:
        return Path(lj).resolve()
    if rj and dr:
        return ((REPO_ROOT / dr).resolve() / "results" / Path(rj).name).resolve()
    return None


def _pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _explore_env() -> dict:
    env = dict(os.environ)
    env["AUTO_RESEARCH_MODE"] = "explore"
    env["AUTO_RESEARCH_QUEUE_DIR"] = str(QUEUE_DIR)
    env["PYTHONUTF8"] = "1"
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    return env


# ---------------------------------------------------------------- commands: lanes

def cmd_submit(a) -> int:
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        print("GPUQ_DENIED: submit requires AUTO_RESEARCH_MODE=explore", file=sys.stderr)
        return 2
    argv = list(a.rre_args)
    if argv and argv[0] == "--":
        argv = argv[1:]
    missing = [k for k in ("--dir", "--script", "--task", "--remote-json") if not _opt(argv, k)]
    if missing:
        print(f"GPUQ_BAD_ARGS missing {' '.join(missing)} (pass run_remote_experiment args after --)", file=sys.stderr)
        return 2
    if _opt(argv, "--node") is not None:
        print("GPUQ_BAD_ARGS: put the node in submit --node, not in the run_remote_experiment args", file=sys.stderr)
        return 2
    if _opt(argv, "--gpu") not in (None, "0") and a.node == "auto":
        print("GPUQ_BAD_ARGS: --gpu other than 0 needs an explicit submit --node", file=sys.stderr)
        return 2
    if any(x in argv for x in ("--dry-run",)):
        print("GPUQ_BAD_ARGS: --dry-run is not a task", file=sys.stderr)
        return 2
    stage = _opt(argv, "--stage") or a.stage
    if _opt(argv, "--stage") is None:
        argv += ["--stage", stage]
    if a.node != "auto" and (a.node in BANNED):
        print(f"GPUQ_BANNED_NODE {a.node}", file=sys.stderr)
        return 2
    vram = int(_opt(argv, "--vram-mib") or a.vram_mib)
    if _opt(argv, "--vram-mib") is None:
        argv += ["--vram-mib", str(vram)]
    task_name = _opt(argv, "--task")
    needs = sorted({x.strip() for x in (a.needs or "").split(",") if x.strip()})
    cfg = config()
    if a.node != "auto" and needs and a.node in cfg["capabilities"] \
            and not set(needs) <= set(cfg["capabilities"][a.node]):
        print(f"GPUQ_NODE_LACKS {a.node} needs={','.join(needs)} has={','.join(cfg['capabilities'][a.node])}",
              file=sys.stderr)
        return 2
    if stage == "probe" and not a.override:
        seen = {t["argv_task"] for t in load()["tasks"]
                if t["topic"] == a.topic and t["stage"] == "probe" and t["status"] != "cancelled"}
        if task_name not in seen and len(seen) >= cfg["probe_versions_max"]:
            print(f"GPUQ_PROBE_CAP topic={a.topic} versions={len(seen)}>={cfg['probe_versions_max']}: "
                  "Stage-0 正式版本已到上限。先核对是不是基准地板/天花板（换任务或止损）；"
                  "确需再跑，征得 idea 总管同意后加 --override \"理由\"。基础设施失败请用 retry，不计入版本。",
                  file=sys.stderr)
            return 4

    if not a.no_check:
        # Preflight and argument check now (same strict preflight run_remote_experiment does), so a broken
        # task fails at the lane instead of after waiting in the queue. Dry-run never touches the network.
        chk = subprocess.run([sys.executable, "-X", "utf8", str(RRE), *argv, "--node", "4090_first_use", "--dry-run"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env=_explore_env(), cwd=str(REPO_ROOT), timeout=600)
        if chk.returncode != 0:
            print("GPUQ_CHECK_FAILED (run_remote_experiment --dry-run):", file=sys.stderr)
            print((chk.stdout + chk.stderr)[-3000:], file=sys.stderr)
            return 2

    def add(d):
        for t in d["tasks"]:
            if t.get("argv_task") == task_name and t["status"] not in TERMINAL:
                if t["argv"] == argv:
                    return ("ALREADY_QUEUED", t)
                return ("TASK_NAME_BUSY", t)
        tid = f"T{d['next']:04d}"
        d["next"] += 1
        t = dict(id=tid, status="pending", lane=a.lane, cid=a.cid, topic=a.topic, stage=stage,
                 priority=int(a.priority), est_gpuh=a.est_gpuh, vram_mib=vram, node_pref=a.node,
                 same_node_as=a.same_node_as or "", share_ok=bool(a.share_ok or "--share-ok" in argv),
                 needs=needs, override=a.override or "",
                 argv=argv, argv_task=task_name, node="", runner_pid=None, attempts=0,
                 created_at=_now(), started_at=None, ended_at=None, rc=None, note=a.note or "",
                 history=[])
        d["tasks"].append(t)
        return ("QUEUED", t)

    tag, t = mutate(add)
    print(f"GPUQ_{tag} id={t['id']} status={t['status']} lane={t['lane']} topic={t['topic']} "
          f"priority={t['priority']} node_pref={t['node_pref']}")
    if tag == "TASK_NAME_BUSY":
        print("  same --task already queued with different args; cancel it or use a new --task", file=sys.stderr)
        return 3
    print(f"  wait: python -X utf8 {HERE / 'gpu_queue.py'} wait --lane {t['lane']}  "
          "(本线任一任务结束或有来信就醒；run_command: WaitMsBeforeAsync=1000, NotificationTimeoutSeconds=14400)")
    return 0


def _result_digest(lj: Path | None, limit: int = 600) -> str:
    """One line about the landed result so the lane need not open the file: Gate-0 verdict when present."""
    if not lj or not lj.is_file():
        return "result: (no local json)"
    try:
        r = json.loads(lj.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return f"result: unreadable {lj}"
    if not isinstance(r, dict):
        return f"result: {type(r).__name__} ({lj.stat().st_size} B)"
    g = r.get("gate0") if isinstance(r.get("gate0"), dict) else {}
    parts = []
    for k in ("stage_stopped", "gate0_passed", "duel_passed"):
        v = r.get(k, g.get(k))
        if v is not None:
            parts.append(f"{k}={v}")
    pr = r.get("probe_receipt") if isinstance(r.get("probe_receipt"), dict) else {}
    inp = pr.get("inputs") if isinstance(pr.get("inputs"), dict) else {}
    if "oracle_or_nominal_sr" in inp:
        parts.append(f"oracle={inp['oracle_or_nominal_sr']}")
    if isinstance(inp.get("baseline_srs"), dict):
        parts.append("baselines=" + ",".join(f"{k}:{v}" for k, v in list(inp["baseline_srs"].items())[:4]))
    for k in ("ours_sr", "ablation_sr"):
        if k in pr:
            parts.append(f"{k}={pr[k]}")
    if not parts:
        parts.append("keys=" + ",".join(list(r.keys())[:12]))
    return ("result: " + " ".join(parts))[:limit]


def _final_line(t: dict) -> str:
    lj = _local_json(t["argv"])
    out = (f"GPUQ_{t['status'].upper()} id={t['id']} lane={t['lane']} topic={t['topic']} stage={t['stage']} "
           f"node={t['node'] or '-'} rc={t['rc']} local_json={lj}")
    if t["status"] == "done":
        out += f"\n  {_result_digest(lj)}"
    out += f"\n  log={QUEUE_DIR / LOG_DIR / (t['id'] + '.log')}"
    if t.get("note"):
        out += f"\n  note: {t['note']}"
    return out


def cmd_wait(a) -> int:
    """--id: one task. --lane: wake on the first task of the lane that ends after now, or on unread mail for the
    lane (one merged wait per lane instead of one wake per job; 12-18 token audit W2/W3)."""
    if not a.id and not a.lane:
        print("GPUQ_BAD_ARGS: wait needs --id or --lane", file=sys.stderr)
        return 2
    deadline = _now() + a.timeout
    done_before = {t["id"] for t in load()["tasks"] if t["status"] in TERMINAL} if a.lane else set()
    while True:
        if a.id:
            t = _find(load(), a.id)
            if t["status"] in TERMINAL:
                print(_final_line(t))
                return 0 if t["status"] == "done" else 1
        else:
            ts = load()["tasks"]
            ended = [t for t in ts if t["lane"] == a.lane and t["status"] in TERMINAL and t["id"] not in done_before]
            if ended:
                for t in ended:
                    print(_final_line(t))
                live = [t for t in ts if t["lane"] == a.lane and t["status"] not in TERMINAL]
                print(f"GPUQ_LANE {a.lane} still_open={len(live)} " + " ".join(f"{t['id']}:{t['status']}" for t in live))
                return 0
            if not a.no_mail:
                try:
                    sys.path.insert(0, str(HERE))
                    import ar_mail  # noqa: PLC0415
                    unread = ar_mail.inbox(a.lane, qdir=QUEUE_DIR)
                except Exception:  # noqa: BLE001 - unknown address or no mailbox: queue only
                    unread = []
                if unread:
                    print(f"GPUQ_LANE_MAIL {a.lane} unread={len(unread)} "
                          + " | ".join(f"{m.get('id')} {m.get('from')}: {str(m.get('subject'))[:60]}" for m in unread[:5]))
                    return 5
        if _now() > deadline:
            print(f"GPUQ_WAIT_TIMEOUT {'id=' + a.id if a.id else 'lane=' + a.lane}")
            return 3
        time.sleep(a.interval)


# ---------------------------------------------------------------- commands: monitor

def _line(t: dict, now: float) -> str:
    age = (now - (t["started_at"] or t["created_at"])) / 60
    where = f"@{t['node']}" if t["node"] else f"pref={t['node_pref']}"
    extra = f" same_node_as={t['same_node_as']}" if t.get("same_node_as") else ""
    return (f"  [{t['status']:<9}] {t['id']} p{t['priority']} {t['lane']}/{t['topic']} {t['stage']} {where} "
            f"{age:.0f}m try={t['attempts']}{extra}{(' | ' + t['note'][:90]) if t.get('note') else ''}")


def cmd_list(a) -> int:
    d = load()
    now = _now()
    rows = [t for t in d["tasks"] if a.all or t["status"] not in TERMINAL
            or (t.get("ended_at") or 0) > now - 6 * 3600]
    rows.sort(key=lambda t: (t["status"] in TERMINAL, t["status"] != "running", t["priority"], t["created_at"]))
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0
    for ln in status_lines(d)[0]:
        print(ln)
    for t in rows:
        print(_line(t, now))
    return 0


def _stop_remote(t: dict) -> str:
    """Best effort stop of the remote side recorded in run_remote_experiment's .pending reservation."""
    lj = _local_json(t["argv"])
    pend = lj.with_name(lj.name + ".pending") if lj else None
    if not pend or not pend.exists():
        return "no remote reservation"
    try:
        st = json.loads(pend.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"unreadable reservation {pend}"
    node, pid, job = st.get("node"), st.get("pid"), st.get("job")
    try:
        if node in G1_NODES and job:
            r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "colab_remote.py"), "cancel", "--job-id", job],
                               capture_output=True, text=True, env=_explore_env(), timeout=120)
            return f"g1 cancel requested job={job} rc={r.returncode} (executor stops it; not instant)"
        if node == "l40s-1":
            return f"l40s job={job}: cancel it in the l40s queue by hand (docs/ARCHITECTURE.md 队列管理)"
        if node and isinstance(pid, int) and pid > 0:
            r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                                node, f"kill {pid} 2>/dev/null; sleep 1; kill -0 {pid} 2>/dev/null && echo ALIVE || echo STOPPED"],
                               capture_output=True, text=True, timeout=40)
            return f"ssh {node} kill {pid}: {r.stdout.strip() or r.stderr.strip()[:80]}"
    except Exception as exc:  # noqa: BLE001 - report, never crash the monitor
        return f"remote stop failed: {type(exc).__name__}"
    return f"reservation without remote pid ({pend})"


def _kill_tree(pid) -> None:
    if not _pid_alive(pid):
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(int(pid), 15)
        except OSError:
            pass


def cmd_cancel(a) -> int:
    t0 = _find(load(), a.id)
    note = ""
    if t0["status"] == "running":
        _kill_tree(t0.get("runner_pid"))
        note = _stop_remote(t0)

    def fn(d):
        t = _find(d, a.id)
        if t["status"] in TERMINAL:
            return t, "already terminal"
        t["history"].append(dict(at=_now(), ev="cancel", by=a.by, why=a.why, remote=note))
        t.update(status="cancelled", ended_at=_now(), note=f"cancelled by {a.by}: {a.why} {note}".strip())
        return t, "ok"

    t, msg = mutate(fn)
    print(f"GPUQ_CANCEL id={t['id']} {msg} | {t['note']}")
    print("  取消是请求不是停机回执：改派前先核实远端确实停了（docs/ARCHITECTURE.md）；改派用新的 --local-json。")
    return 0


def cmd_prio(a) -> int:
    def fn(d):
        t = _find(d, a.id)
        t["history"].append(dict(at=_now(), ev="prio", old=t["priority"], new=a.priority, by=a.by))
        t["priority"] = int(a.priority)
        return t
    t = mutate(fn)
    print(f"GPUQ_PRIO id={t['id']} priority={t['priority']} status={t['status']}")
    return 0


def cmd_move(a) -> int:
    if a.node != "auto" and a.node in BANNED:
        print(f"GPUQ_BANNED_NODE {a.node}", file=sys.stderr)
        return 2

    def fn(d):
        t = _find(d, a.id)
        if t["status"] != "pending":
            return t, f"only pending tasks move (status={t['status']}); cancel, verify the remote stopped, resubmit"
        lj = _local_json(t["argv"])
        if lj and lj.with_name(lj.name + ".pending").exists():
            return t, "a remote reservation exists: it resumes on its original node only"
        t["history"].append(dict(at=_now(), ev="move", old=t["node_pref"], new=a.node, by=a.by))
        t["node_pref"] = a.node
        return t, "ok"
    t, msg = mutate(fn)
    print(f"GPUQ_MOVE id={t['id']} node_pref={t['node_pref']} {msg}")
    return 0 if msg == "ok" else 3


def cmd_retry(a) -> int:
    def fn(d):
        t = _find(d, a.id)
        if t["status"] not in ("failed", "cancelled"):
            return t, f"status={t['status']}"
        t["history"].append(dict(at=_now(), ev="retry", by=a.by))
        t.update(status="pending", runner_pid=None, rc=None, ended_at=None, started_at=None,
                 note=f"manual retry by {a.by}")
        return t, "ok"
    t, msg = mutate(fn)
    print(f"GPUQ_RETRY id={t['id']} {msg}")
    return 0 if msg == "ok" else 3


# ---------------------------------------------------------------- runner (one per task, detached)

def cmd_run(a) -> int:
    t = _find(load(), a.id)
    cfg = config()
    logs = QUEUE_DIR / LOG_DIR
    logs.mkdir(parents=True, exist_ok=True)
    alive = logs / f"{t['id']}.alive"
    argv = [sys.executable, "-X", "utf8", str(RRE), *t["argv"], "--node", t["node"]]
    with open(logs / f"{t['id']}.log", "ab") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {t['attempts']} node={t['node']}\n".encode())
        log.write((shlex.join(argv) + "\n").encode("utf-8", "replace"))
        log.flush()
        p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=_explore_env(), cwd=str(REPO_ROOT))
        while True:
            alive.write_text(f"{p.pid} {_now():.0f}", encoding="utf-8")
            try:
                rc = p.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                continue
    lj = _local_json(t["argv"])
    still_remote = bool(lj and lj.with_name(lj.name + ".pending").exists())

    def fn(d):
        x = _find(d, a.id)
        if x["status"] != "running" or x.get("run_token") != a.token:
            return x  # cancelled or taken over meanwhile
        x["rc"] = rc
        x["history"].append(dict(at=_now(), ev="exit", rc=rc, node=x["node"], remote_pending=still_remote))
        if rc == 0:
            x.update(status="done", ended_at=_now(), runner_pid=None)
        elif rc == 1 and still_remote and x["attempts"] < cfg["max_attempts"]:
            # Remote job still owns the reservation (e.g. max-wait hit): requeue on the same node; the next run
            # resumes the same attempt instead of launching a second one.
            x.update(status="pending", node_pref=x["node"], runner_pid=None, started_at=None,
                     note=f"remote still running, auto-resume #{x['attempts'] + 1} on {x['node']}")
        else:
            x.update(status="failed", ended_at=_now(), runner_pid=None,
                     note=f"rc={rc}{' (remote reservation kept)' if still_remote else ''}; see log")
        return x
    x = mutate(fn)
    alive.unlink(missing_ok=True)
    return 0 if x["status"] == "done" else 1


def _spawn_runner(tid: str, token: str) -> int:
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "run", "--id", tid, "--token", token]
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
              env=_explore_env(), cwd=str(REPO_ROOT), close_fds=True)
    if os.name == "nt":
        base = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        try:  # outlive the dispatcher even if it runs inside a job object
            return subprocess.Popen(cmd, creationflags=base | 0x01000000, **kw).pid  # CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            return subprocess.Popen(cmd, creationflags=base, **kw).pid
    return subprocess.Popen(cmd, start_new_session=True, **kw).pid


# ---------------------------------------------------------------- node selection

def _gpu_overview() -> dict[str, dict]:
    """node id -> {state, util, used, free, active} for GPU 0, from the local GPU manager (no SSH)."""
    try:
        req = urllib.request.Request(GPU_MANAGER_URL)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=8) as r:
            data = json.load(r)
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for n in data.get("nodes", []):
        gpus = ((n.get("data") or {}).get("gpus") or [])
        g0 = next((g for g in gpus if g.get("index") == 0), None)
        if not g0:
            out[n.get("id")] = dict(state=n.get("state"), ok=False)
            continue
        out[n.get("id")] = dict(state=n.get("state"), ok=n.get("state") == "online",
                                util=float(g0.get("utilization") or 0), used=float(g0.get("memory_used_mib") or 0),
                                free=float(g0.get("memory_free_mib") or 0),
                                active=[x.get("task") or x.get("task_name") or str(x) for x in (g0.get("active_tasks") or [])])
    return out


class _Pool:
    def __init__(self, d: dict, cfg: dict):
        self.cfg = cfg
        self.gm = _gpu_overview()
        self.running = [t for t in d["tasks"] if t["status"] == "running"]
        self._l40s = None
        self._remote = None
        self.events: list[str] = []

    def on_node(self, node: str) -> list[dict]:
        return [t for t in self.running if t["node"] == node]

    def capable(self, node: str, t: dict) -> bool:
        needs = set(t.get("needs") or ())
        return not needs or needs <= set(self.cfg["capabilities"].get(node, ()))

    def l40s_ok(self) -> bool:
        if any(t["node"] == "l40s-1" and _now() - (t["started_at"] or 0) < self.cfg["l40s_settle_s"] for t in self.running):
            return False
        if self._l40s is None:
            try:
                sys.path.insert(0, str(HERE))
                import wait_job_done as w  # noqa: PLC0415
                live = w.l40s_live_counts()
                self._l40s = bool(live and live["daemon_alive"] and live["pending"] == 0)
            except Exception:  # noqa: BLE001
                self._l40s = False
        return self._l40s

    def ssh_ok(self, node: str, t: dict) -> bool:
        g = self.gm.get(node)
        if not g or not g.get("ok") or node in BANNED or not self.capable(node, t):
            return False
        mine = self.on_node(node)
        mine_names = {x["argv_task"] for x in mine}
        foreign = [x for x in g["active"] if not any(n and n in x for n in mine_names)]
        if not mine:
            return (not foreign and g["util"] <= self.cfg["idle_util_pct"] and g["used"] <= self.cfg["idle_used_mib"]
                    and g["free"] >= t["vram_mib"] + 1024)
        # 合跑：双方都 share_ok、未超上限、算力与显存仍有余量（AGENTS §3）
        fresh = sum(x["vram_mib"] for x in mine if _now() - (x["started_at"] or 0) < 300)
        return (t["share_ok"] and all(x["share_ok"] for x in mine) and not foreign
                and len(mine) < self.cfg["share_max_tasks"] and g["util"] <= self.cfg["share_max_util_pct"]
                and g["free"] - fresh >= t["vram_mib"] + 2048)

    def remote(self) -> str | None:
        """Same fallback chain as run_remote_experiment._select_auto_node after l40s: idle office-browser Colab,
        boden-4090d (< 3 in flight, counting tasks this dispatcher already started), platform Colab."""
        if self._remote is None:
            self._remote = {"colab": False, "boden": 999, "g1": False}
            try:
                sys.path.insert(0, str(HERE))
                import run_remote_experiment as rre  # noqa: PLC0415
                if rre.COLAB_GRABBER_CLI.is_file():
                    r = subprocess.run([sys.executable, "-X", "utf8", str(rre.COLAB_GRABBER_CLI), "--daemon-status"],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6)
                    if r.returncode == 0:
                        cb = json.loads(r.stdout)
                        self._remote["colab"] = bool(cb.get("cdp_online") and cb.get("schedulable_idle")
                                                     and not cb.get("active_background_job"))
            except Exception:  # noqa: BLE001
                pass
            try:
                import colab_remote as g1  # noqa: PLC0415
                st = g1.query_remote_status(REPO_ROOT, "origin", timeout=10, inspect_in_flight=True)
                self._remote["boden"] = int(st.get("boden_in_flight_count", 999))
                self._remote["g1"] = True
            except Exception:  # noqa: BLE001
                pass
        if self._remote["colab"] and not self.on_node("colab"):
            return "colab"
        mine_boden = [t for t in self.on_node("boden-4090d") if _now() - (t["started_at"] or 0) < 600]
        if self._remote["g1"] and self._remote["boden"] + len(mine_boden) < self.cfg["boden_max"] \
                and len(self.on_node("boden-4090d")) < self.cfg["boden_max"]:
            return "boden-4090d"
        return "colab-g1" if self._remote["g1"] else None

    def pick(self, t: dict, d: dict) -> str | None:
        if t.get("same_node_as"):
            ref = next((x for x in d["tasks"] if x["id"] == t["same_node_as"]), None)
            if not ref or not ref["node"]:
                return None
            want = ref["node"]
            return want if (want == "l40s-1" or want in G1_NODES or self.ssh_ok(want, t)) else None
        pref = t["node_pref"]
        if pref != "auto":
            if pref == "l40s-1" or pref in ("colab", "colab-g1", "colab-g4", "colab-l4", "colab-t4"):
                return pref
            if pref == "boden-4090d":
                return pref if len(self.on_node(pref)) < self.cfg["boden_max"] else None
            return pref if self.ssh_ok(pref, t) else None
        for node in self.cfg["order"]:
            if node == "l40s-1":
                if self.capable(node, t) and self.l40s_ok():
                    return node
            elif node == "remote":
                r = self.remote()
                if r and self.capable(r, t):
                    return r
            elif self.ssh_ok(node, t):
                return node
        return None


def dispatch_pass(dry: bool = False) -> list[str]:
    cfg = config()
    events: list[str] = []
    logs = QUEUE_DIR / LOG_DIR

    # 1) reconcile runners that died without recording an exit (crash, reboot, killed dispatcher tree)
    def recon(d):
        for t in d["tasks"]:
            if t["status"] != "running":
                continue
            alive_f = logs / f"{t['id']}.alive"
            try:
                beat = float(alive_f.read_text(encoding="utf-8").split()[1])
            except (OSError, IndexError, ValueError):
                beat = t["started_at"] or 0
            beat_age = _now() - beat
            # The runner rewrites its .alive file every 60 s; a stale beat means dead even if the PID was reused.
            if beat_age < cfg["runner_stale_s"] and (_pid_alive(t.get("runner_pid")) or beat_age < 120):
                continue
            lj = _local_json(t["argv"])
            still_remote = bool(lj and lj.with_name(lj.name + ".pending").exists())
            t["history"].append(dict(at=_now(), ev="runner_lost", node=t["node"], remote_pending=still_remote))
            if lj and lj.exists() and not still_remote:
                t.update(status="done", ended_at=_now(), runner_pid=None, note="runner lost after result landed")
            elif t["attempts"] < cfg["max_attempts"]:
                t.update(status="pending", node_pref=t["node"] if still_remote else t["node_pref"],
                         runner_pid=None, started_at=None, note="runner lost; auto-requeued (resumes the same attempt)")
            else:
                t.update(status="failed", ended_at=_now(), runner_pid=None, note="runner lost too often")
            events.append(f"RECONCILED {t['id']} -> {t['status']}")
    if not dry:
        mutate(recon)

    # 2) place pending tasks in priority order; a task that cannot be placed does not block the others
    d = load()
    pool = _Pool(d, cfg)
    pending = sorted((t for t in d["tasks"] if t["status"] == "pending"), key=lambda t: (t["priority"], t["created_at"]))
    placed: list[tuple[str, str]] = []
    for t in pending:
        node = pool.pick(t, d)
        if not node:
            continue
        placed.append((t["id"], node))
        t["node"] = node
        t["started_at"] = _now()
        pool.running.append(t)
        if node == "l40s-1":
            pool._l40s = False  # one task per pass; the next one waits until it shows in the l40s queue
    if dry:
        return [f"WOULD_DISPATCH {tid} -> {n}" for tid, n in placed]

    for tid, node in placed:
        def start(dd, tid=tid, node=node):
            t = _find(dd, tid)
            if t["status"] != "pending":
                return None
            t.update(status="running", node=node, started_at=_now(), attempts=t["attempts"] + 1, runner_pid=-1,
                     run_token=uuid.uuid4().hex)
            t["history"].append(dict(at=_now(), ev="dispatch", node=node))
            return t
        st = mutate(start)
        if st is None:
            continue
        pid = _spawn_runner(tid, st["run_token"])

        def setpid(dd, tid=tid, pid=pid):
            t = _find(dd, tid)
            if t["status"] == "running" and t.get("runner_pid") == -1:
                t["runner_pid"] = pid
        mutate(setpid)
        events.append(f"DISPATCHED {tid} -> {node} runner={pid}")
    idle = [n for n in cfg["order"] if n not in ("l40s-1", "remote") and pool.ssh_ok(n, dict(vram_mib=0, share_ok=False))]
    _atomic_write(QUEUE_DIR / HEARTBEAT, dict(at=_now(), pid=os.getpid(), events=events[-20:], idle_ssh=idle,
                                               pending=sum(1 for t in load()["tasks"] if t["status"] == "pending")))
    return events


def cmd_dispatch(a) -> int:
    with _file_lock(QUEUE_DIR / DISPATCH_LOCK, blocking=False) as got:
        if not got:
            print("GPUQ_DISPATCHER_ALREADY_RUNNING")
            return 0
        while True:
            try:
                for e in dispatch_pass(dry=a.dry_run):
                    print(f"{time.strftime('%m-%d %H:%M:%S')} {e}", flush=True)
            except SystemExit as exc:
                print(f"{time.strftime('%m-%d %H:%M:%S')} PASS_ERROR {exc}", flush=True)
            except Exception as exc:  # noqa: BLE001 - the dispatcher must outlive one bad pass
                print(f"{time.strftime('%m-%d %H:%M:%S')} PASS_ERROR {type(exc).__name__}: {exc}", flush=True)
            if not a.loop:
                return 0
            time.sleep(a.interval)


# ---------------------------------------------------------------- patrol

def status_lines(d: dict | None = None) -> tuple[list[str], list[str]]:
    """Lines and alerts for wait_job_done --full-patrol section [8]."""
    d = d or load()
    cfg = config()
    now = _now()
    ts = d["tasks"]
    pend = [t for t in ts if t["status"] == "pending"]
    run = [t for t in ts if t["status"] == "running"]
    fail = [t for t in ts if t["status"] == "failed" and (t.get("ended_at") or 0) > now - 6 * 3600]
    hb = _read_json(QUEUE_DIR / HEARTBEAT, {})
    hb_age = now - float(hb.get("at") or 0) if isinstance(hb, dict) and hb.get("at") else None
    disp = "never" if hb_age is None else (f"up({hb_age:.0f}s)" if hb_age <= cfg["dispatcher_stale_s"] else f"DOWN({hb_age / 60:.0f}m)")
    idle = hb.get("idle_ssh", []) if isinstance(hb, dict) else []
    lines = [f"GPUQ | pending={len(pend)} running={len(run)} failed6h={len(fail)} | dispatcher={disp} | "
             f"idle_ssh={','.join(idle) or '-'}"]
    alerts = []
    if pend and (hb_age is None or hb_age > cfg["dispatcher_stale_s"]):
        alerts.append(f"GPUQ_DISPATCHER_DOWN pending={len(pend)} (查计划任务 AutoResearch-GPUQ-Dispatcher 与 gpu_dispatcher.log；"
                      "临时可跑 gpu_queue.py dispatch --loop)")
    for t in run:
        mw = int(_opt(t["argv"], "--max-wait") or 14400)
        if t["started_at"] and now - t["started_at"] > mw + 3600:
            alerts.append(f"GPUQ_TASK_OVERDUE {t['id']} {t['lane']}/{t['topic']} @{t['node']} {(now - t['started_at']) / 3600:.1f}h")
    for t in pend:
        if now - t["created_at"] > 6 * 3600:
            alerts.append(f"GPUQ_TASK_STARVING {t['id']} {t['lane']}/{t['topic']} pref={t['node_pref']} "
                          f"{(now - t['created_at']) / 3600:.1f}h")
    for t in fail:
        alerts.append(f"GPUQ_TASK_FAILED {t['id']} {t['lane']}/{t['topic']} @{t['node'] or '-'} ({t.get('note', '')[:60]})")
    return lines, alerts


def cmd_status(a) -> int:
    lines, alerts = status_lines()
    print("\n".join(lines + [f"  {x}" for x in alerts]))
    return 0


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="统一用卡任务队列（入队 / 等待 / 分发 / 调序 / 取消 / 改派 / 重试）")
    sp = ap.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("submit", help="方向调研子对话：把一次 run_remote_experiment 调用入队（其参数放在 -- 之后，不带 --node）")
    s.add_argument("--lane", required=True, help="战线名（nv_lanes.json 里的 name）")
    s.add_argument("--cid", default="", help="本对话 ID，完赛提醒与点名用")
    s.add_argument("--topic", required=True, help="题号")
    s.add_argument("--stage", choices=("probe", "confirm"), default="probe")
    s.add_argument("--priority", type=int, default=50, help="越小越先；Stage-0 探针建议 40，Tier-2 确认 30")
    s.add_argument("--est-gpuh", type=float, default=0.0)
    s.add_argument("--vram-mib", type=int, default=6000)
    s.add_argument("--node", default="auto", help="auto（默认）或指定节点")
    s.add_argument("--same-node-as", default="", help="与某任务同卡（G12：同一对比拆成多个任务时用）")
    s.add_argument("--share-ok", action="store_true", help="允许与其他 share_ok 任务合跑（测墙钟/FPS 的禁用）")
    s.add_argument("--needs", default="", help="任务依赖的包，逗号分隔（robosuite,robomimic,metaworld,mani_skill）；只派到已核实装齐的节点")
    s.add_argument("--override", default="", help="超出 Stage-0 版本上限时的放行理由（须 idea 总管同意）")
    s.add_argument("--no-check", action="store_true", help="跳过入队时的 dry-run 预检")
    s.add_argument("--note", default="")
    s.add_argument("rre_args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_submit)

    s = sp.add_parser("wait", help="零 token 等：--id 等单个任务；--lane 等本线任一任务结束或有来信（推荐）")
    s.add_argument("--id", default="")
    s.add_argument("--lane", default="")
    s.add_argument("--no-mail", action="store_true", help="--lane 时不看信箱")
    s.add_argument("--timeout", type=int, default=14400)
    s.add_argument("--interval", type=int, default=30)
    s.set_defaults(fn=cmd_wait)

    s = sp.add_parser("list", help="看队列")
    s.add_argument("--all", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_list)

    s = sp.add_parser("status", help="巡检摘要与告警")
    s.set_defaults(fn=cmd_status)

    for name, fn, extra in (("cancel", cmd_cancel, "why"), ("prio", cmd_prio, "priority"),
                            ("move", cmd_move, "node"), ("retry", cmd_retry, None)):
        s = sp.add_parser(name)
        s.add_argument("--id", required=True)
        s.add_argument("--by", default="monitor")
        if extra == "why":
            s.add_argument("--why", default="")
        elif extra == "priority":
            s.add_argument("--priority", type=int, required=True)
        elif extra == "node":
            s.add_argument("--node", required=True)
        s.set_defaults(fn=fn)

    s = sp.add_parser("dispatch", help="分发器：--loop 常驻（仓库管理以守护进程拉起）")
    s.add_argument("--loop", action="store_true")
    s.add_argument("--interval", type=int, default=60)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_dispatch)

    s = sp.add_parser("run", help=argparse.SUPPRESS)
    s.add_argument("--id", required=True)
    s.add_argument("--token", required=True)
    s.set_defaults(fn=cmd_run)

    a = ap.parse_args(argv)
    if a.cmd in ("cancel", "prio", "move", "retry", "dispatch") and os.environ.get("AUTO_RESEARCH_MODE") != "explore" \
            and not getattr(a, "dry_run", False):
        print(f"GPUQ_DENIED: {a.cmd} requires AUTO_RESEARCH_MODE=explore", file=sys.stderr)
        return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
