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
import re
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
CAPABILITIES_FILE = "node_capabilities.json"
CURSORS = "lane_cursors.json"
LOG_DIR = "gpu_task_logs"
TERMINAL = ("done", "failed", "cancelled")
GPU_MANAGER_URL = "http://127.0.0.1:8765/api/overview"
G1_NODES = ("boden-4090d", "colab-g1", "colab-g4", "colab-l4", "colab-t4")
REMOTE_FALLBACK_ORDER = ("colab", "boden-4090d", "colab-g1")
BANNED = {"4090_first_use", "qianlei", "qianlei-1", "qianlei-2", "5090_westc", "5090_westd",
          "4090_youxian1", "4090_youxian2", "westd", "westd:48571", "featurize-3", "local"}

DEFAULT_NODE_ENV = {
    "l40s-1": {
        "interpreter": "/opt/conda/bin/python",
        "env_version": "py311-torch2.7.1-cu128",
        "verified_at": "2026-12-19T12:40:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "robosuite", "robomimic", "metaworld"],
        "isolated_packages": {},
    },
    "4090-A": {
        "interpreter": "/home/zhaobo/a2r-e10/py311/bin/python",
        "env_version": "py311-torch2.7-cu128",
        "verified_at": "2026-12-19T12:40:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {
            "mujoco": "2026-12-19 wave_mt50_sota/pydeps numpy 2.5.5/mujoco import error; re-verify before restoring",
            "metaworld": "2026-12-19 wave_mt50_sota/pydeps numpy 2.5.5/mujoco import error; re-verify before restoring",
        },
    },
    "4090-B": {
        "interpreter": "/home/zhaobo/a2r-e10/py311/bin/python",
        "env_version": "py311-torch2.7-cu128",
        "verified_at": "2026-12-16T00:00:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {},
    },
    "4090-C": {
        "interpreter": "/home/zhaobo/a2r-environments/envs/train-3de9461f2664/bin/python",
        "env_version": "py311-train",
        "verified_at": "2026-12-16T00:00:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {},
    },
    "4090-D": {
        "interpreter": "/home/zhaobo/a2r-e10/py311/bin/python",
        "env_version": "py311-torch2.7-cu128",
        "verified_at": "2026-12-19T12:40:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {},
    },
    "4090-E": {
        "interpreter": "/home/bozhao/a2r-e10/py311/bin/python",
        "env_version": "py311",
        "verified_at": "2026-12-16T00:00:00Z",
        "packages": ["torch", "gymnasium"],
        "isolated_packages": {},
    },
    "5090-A": {
        "interpreter": "/home/zyl5090/a2r-e10/py311/bin/python",
        "env_version": "py311",
        "verified_at": "2026-12-16T00:00:00Z",
        "packages": ["torch", "gymnasium"],
        "isolated_packages": {},
    },
    "boden-4090d": {
        "interpreter": "remote-sim311",
        "env_version": "boden-shared-sim311",
        "verified_at": "2026-12-17T00:00:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {},
    },
    "colab": {
        "interpreter": "python3",
        "env_version": "colab-browser",
        "verified_at": "2026-12-19T12:40:00Z",
        "packages": ["torch", "gymnasium"],
        "isolated_packages": {},
    },
    "colab-g1": {
        "interpreter": "python3",
        "env_version": "colab-platform-l4",
        "verified_at": "2026-12-24T17:45:00Z",
        "packages": ["torch", "mujoco", "gymnasium", "metaworld"],
        "isolated_packages": {
            "mujoco": "2026-12-24 T0181 (NV504-10) py313 remote env missing mujoco; re-verify before restoring",
            "metaworld": "2026-12-24 T0181 (NV504-10) py313 remote env missing mujoco/metaworld; re-verify before restoring",
        },
    },
}

DEFAULT_CONFIG = {
    # auto 选卡顺序。"remote" 代表 run_remote_experiment 的远端兜底（本机 Colab → boden(<3) → 平台 Colab）。
    # 实验室 4090 和 5090 只在「空闲」时用：无登记任务、利用率与显存占用都低于阈值。要给 a2r 留卡就把节点从这里删掉。
    "order": ["l40s-1", "4090-D", "remote", "4090-A", "4090-C", "4090-B", "4090-E", "5090-A"],
    "idle_util_pct": 15,
    "idle_used_mib": 2500,
    "node_idle_used_mib": {"4090-D": 7000, "4090-A": 12500},
    "share_max_tasks": 2,        # 同卡合跑上限（仅双方都 share_ok）
    "share_max_util_pct": 60,
    "l40s_settle_s": 180,         # 刚派到 L40S 的单在其队列里出现前，不再往 L40S 派
    "boden_max": 4,
    "max_attempts": 3,            # 远端仍在跑 / runner 掉线时自动续收的次数
    "runner_stale_s": 600,        # runner 心跳超过这么久没更新视为掉线
    "dispatcher_stale_s": 300,
    "capability_stale_days": 14,  # 能力实测超过此天数在巡检报过期
    "probe_versions_max": 4,      # 同题 Stage-0 正式方案版本上限（按 topic + plan_version），超出要 --override
    # 节点已核实的包（可被 node_capabilities.json / gpu_queue_config.json 覆盖）。
    "capabilities": {
        "l40s-1": ["torch", "mujoco", "gymnasium", "robosuite", "robomimic", "metaworld"],
        "4090-A": ["torch", "gymnasium"],  # mujoco/metaworld 在 DEFAULT_NODE_ENV 中隔离，复测通过后恢复
        "4090-B": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-C": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-D": ["torch", "mujoco", "gymnasium", "metaworld"],
        "4090-E": ["torch", "gymnasium"],
        "5090-A": ["torch", "gymnasium"],
        "boden-4090d": ["torch", "mujoco", "gymnasium", "metaworld"],
        "colab": ["torch", "gymnasium"],
        "colab-g1": ["torch", "gymnasium"],  # mujoco/metaworld 在 DEFAULT_NODE_ENV 中隔离，复测通过后恢复
    },
    "node_env": DEFAULT_NODE_ENV,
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
    cfg = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
           for k, v in DEFAULT_CONFIG.items()}
    cfg["node_env"] = {n: dict(meta) for n, meta in DEFAULT_NODE_ENV.items()}
    user = _read_json(QUEUE_DIR / CONFIG, {})
    if isinstance(user, dict):
        for k, v in user.items():
            if k == "node_env" and isinstance(v, dict):
                for n, meta in v.items():
                    if isinstance(meta, dict):
                        base = dict(cfg["node_env"].get(n, {}))
                        base.update(meta)
                        cfg["node_env"][n] = base
            elif k in DEFAULT_CONFIG:
                cfg[k] = v
    cap_file = _read_json(QUEUE_DIR / CAPABILITIES_FILE, {})
    if isinstance(cap_file, dict):
        nodes_map = cap_file.get("nodes") if isinstance(cap_file.get("nodes"), dict) else cap_file
        if isinstance(nodes_map, dict):
            for n, meta in nodes_map.items():
                if isinstance(meta, dict):
                    base = dict(cfg["node_env"].get(n, {}))
                    base.update(meta)
                    cfg["node_env"][n] = base
    return cfg


def node_capability_info(node: str, cfg: dict) -> dict:
    """Return effective verified package info for a node, honoring isolated_packages."""
    env_map = cfg.get("node_env") or {}
    caps_map = cfg.get("capabilities") or {}
    if node in env_map and isinstance(env_map[node], dict):
        meta = env_map[node]
        pkgs = set(meta.get("packages") or ())
        iso = dict(meta.get("isolated_packages") or {})
        eff = pkgs - set(iso.keys())
        return {
            "known": True,
            "packages": sorted(eff),
            "isolated": iso,
            "interpreter": meta.get("interpreter", ""),
            "env_version": meta.get("env_version", ""),
            "verified_at": meta.get("verified_at", ""),
        }
    if node in caps_map and isinstance(caps_map[node], (list, tuple, set)):
        return {
            "known": True,
            "packages": sorted(set(caps_map[node])),
            "isolated": {},
            "interpreter": "",
            "env_version": "",
            "verified_at": "",
        }
    return {"known": False, "packages": [], "isolated": {}, "interpreter": "", "env_version": "", "verified_at": ""}


def check_needs(node: str, needs: list[str] | set[str], cfg: dict) -> tuple[bool, str]:
    req = sorted({str(x).strip() for x in (needs or ()) if str(x).strip()})
    if not req:
        return True, ""
    info = node_capability_info(node, cfg)
    if not info["known"]:
        return False, f"unknown capability for {node} (needs={','.join(req)})"
    iso_hits = [p for p in req if p in info["isolated"]]
    if iso_hits:
        reasons = "; ".join(f"{p}({info['isolated'][p]})" for p in iso_hits)
        return False, f"isolated={reasons}"
    missing = [p for p in req if p not in set(info["packages"])]
    if missing:
        return False, f"needs={','.join(req)} has={','.join(info['packages']) or '-'}"
    return True, ""


def task_event_key(t: dict) -> str:
    return f"{t['id']}#{int(t.get('attempts') or 0)}"


def _file_sha256(path: Path | None) -> str:
    if not path or not path.is_file():
        return ""
    import hashlib
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def load_cursors() -> dict:
    d = _read_json(QUEUE_DIR / CURSORS, {})
    return d if isinstance(d, dict) else {}


def ack_lane_keys(lane: str, keys: list[str]) -> list[str]:
    clean = [k.strip() for k in keys if k and k.strip()]
    if not clean:
        return []
    with _file_lock(QUEUE_DIR / "lane_cursors.lock") as got:
        if not got:
            raise SystemExit("GPUQ_CURSOR_LOCK_TIMEOUT")
        cur = load_cursors()
        entry = cur.get(lane) if isinstance(cur.get(lane), dict) else {}
        acked = list(entry.get("acked") or [])
        seen = set(acked)
        added = []
        for k in clean:
            if k not in seen:
                acked.append(k)
                seen.add(k)
                added.append(k)
        # Keep bounded tail while retaining recent history
        if len(acked) > 2000:
            acked = acked[-2000:]
        cur[lane] = {"acked": acked, "updated_at": _now()}
        _atomic_write(QUEUE_DIR / CURSORS, cur)
        return added


def unconsumed_for_lane(lane: str, tasks: list[dict], cursors: dict | None = None) -> list[dict]:
    cur = load_cursors() if cursors is None else cursors
    entry = cur.get(lane) if isinstance(cur.get(lane), dict) else {}
    acked = set(entry.get("acked") or ())
    out = [t for t in tasks if t.get("lane") == lane and t.get("status") in TERMINAL and task_event_key(t) not in acked]
    out.sort(key=lambda t: (t.get("ended_at") or t.get("created_at") or 0, t["id"]))
    return out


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
        return (REPO_ROOT / lj).resolve()
    if rj and dr:
        return ((REPO_ROOT / dr).resolve() / "results" / Path(rj).name).resolve()
    return None


def _general_gpt_key(lane, topic, task) -> bool:
    return bool(lane == "gpt" and isinstance(topic, str) and isinstance(task, str)
                and re.fullmatch(r"NV[1-9]\d*-\d{2,}", topic)
                and re.fullmatch(re.escape(topic) + r"-general-execution-\d{4,}-[0-9a-f]{10}", task))


def _general_gpt_task(t: dict) -> bool:
    return _general_gpt_key(t.get("lane"), t.get("topic"), t.get("argv_task"))


def _general_pending_file(t: dict) -> Path | None:
    result = _local_json(t.get("argv") or [])
    return result.with_name(result.name + ".pending") if result else None


def _general_first_dispatch(t: dict) -> bool:
    pending = _general_pending_file(t)
    return (pending is not None and t.get("attempts") == 0 and not t.get("node")
            and not t.get("resume_attempt") and not t.get("attempt_records")
            and not t.get("reconcile_needed") and not os.path.lexists(pending)
            and not os.path.lexists(_local_json(t["argv"]))
            and not any(item.get("ev") == "dispatch" for item in t.get("history") or []))


def _general_reservation_attempt(t: dict) -> str | None:
    pending = _general_pending_file(t)
    node = t.get("node")
    if pending is None or pending.resolve() != pending or not node or node in BANNED:
        return None
    try:
        state = json.loads(pending.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    attempt = state.get("attempt")
    rdir = state.get("rdir")
    pid = state.get("pid")
    job = state.get("job")
    if (not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt)
            or not isinstance(state.get("request"), str) or not re.fullmatch(r"[0-9a-f]{64}", state["request"])
            or state.get("task") != t["argv_task"] or _opt(t["argv"], "--task") != t["argv_task"]
            or state.get("node") != node
            or not {"pid", "job", "request", "rdir", "task"} <= state.keys()
            or not isinstance(rdir, str)):
        return None
    if node in G1_NODES:
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", t["argv_task"]).strip("_")[:36]
        expected_job = f"{slug}_{attempt[:12]}"
        if job != expected_job or rdir != f"colab_bridge/{expected_job}" or pid is not None:
            return None
    elif not rdir.startswith("/") or not rdir.endswith("/" + attempt):
        return None
    elif node == "l40s-1":
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", t["argv_task"]).lower()
        if (not _valid_l40s_reservation(state, t)[0]
                or not re.fullmatch(r"p[1-9]\d*_" + re.escape(f"{slug}_{attempt[:12]}"), job)):
            return None
    elif type(pid) is not int or pid <= 0:
        return None
    tracked = t.get("resume_attempt")
    if tracked and tracked != attempt:
        return None
    for record in (t.get("attempt_records") or []) + (t.get("history") or []):
        old_attempt = record.get("remote_attempt")
        if isinstance(old_attempt, str) and re.fullmatch(r"[0-9a-f]{32}", old_attempt):
            if old_attempt != attempt or record.get("node") not in (None, "", node):
                return None
    return attempt


def _general_harvest_logged(t: dict, log: Path, sha256: str) -> bool:
    if not sha256:
        return False
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            tail = stream.read().decode("utf-8", "replace")
    except OSError:
        return False
    header = f" attempt {t['attempts']} node={t['node']}"
    start = tail.rfind("\n=== ")
    if start < 0:
        return False
    section = tail[start + 1:].splitlines()
    if not section[0].endswith(header):
        return False
    pattern = (r"REMOTE_JOB_HARVESTED node=" + re.escape(t["node"]) + r" task=" + re.escape(t["argv_task"])
               + r" attempt=([0-9a-f]{32})(?: job_id=\S+)? sha256=" + re.escape(sha256) + r" bytes=\d+ local_json=.+")
    matches = [match[1] for line in section[1:] if (match := re.fullmatch(pattern, line))]
    return len(matches) == 1 and t.get("resume_attempt") in (None, "", matches[0])


def _general_hold(t: dict, note: str) -> None:
    t.update(status="failed", ended_at=_now(), runner_pid=None, reconcile_needed=True, note=note)


def _pending_attempt(path: Path) -> str:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return str(state.get("attempt") or "") if isinstance(state, dict) else ""
    except (OSError, ValueError):
        return ""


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

def _version_consumes_slot(row: dict) -> bool:
    """Whether a probe task row still occupies a Stage-0 plan-version slot (P1-4c)."""
    st_val = row.get("status")
    if st_val in ("failed", "cancelled"):
        # Only release a probe version slot when reconciled clean, no leftover .pending reservation, and no output JSON.
        if row.get("reconcile_needed") is True:
            return True
        lj = _local_json(row.get("argv") or [])
        if lj and (lj.with_name(lj.name + ".pending").exists() or lj.is_file()):
            return True
        return False
    return True


def _probe_cap_reached(tasks: list[dict], topic: str, version_key: str, cfg: dict, *, exclude_tid: str = "") -> tuple[bool, int]:
    seen = {
        (row.get("plan_version") or row["argv_task"])
        for row in tasks
        if row.get("id") != exclude_tid
        and row.get("topic") == topic
        and row.get("stage") == "probe"
        and _version_consumes_slot(row)
    }
    return (version_key not in seen and len(seen) >= cfg["probe_versions_max"]), len(seen)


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
    if a.node == "l40s-1" and not (a.same_node_as or "").strip() and not (a.override or "").strip():
        print(
            "GPUQ_L40S_AUTO_ROUTED: 未声明 --same-node-as（且无 --override），已自动转为 --node auto"
            "（l40s-1 空闲时仍首选，正忙时自动分流至其他空卡，避免硬塞干等）。",
            file=sys.stderr,
        )
        a.node = "auto"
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
    timing_exclusive = bool(getattr(a, "timing", False))
    if timing_exclusive and (bool(a.share_ok) or "--share-ok" in argv):
        print("GPUQ_BAD_ARGS: --timing conflicts with --share-ok (timing runs must be exclusive)", file=sys.stderr)
        return 2
    share_ok = bool(a.share_ok or "--share-ok" in argv)
    plan_version = (getattr(a, "plan_version", "") or "").strip()
    suite = (getattr(a, "suite", "") or "").strip()
    substage = (getattr(a, "substage", "") or "").strip()
    cfg = config()
    # Role-based token-guard (2026-12-24, shared with wait_job_done.py via context_watermarks.py):
    # - SOFT..HARD: allow submit (never interrupt active experiments), emit auto-rotate hint.
    # - >=HARD: block ONLY new managed GPU submissions (wait/query/collect/handover stay unblocked),
    #   and point directly to zero-gap `context_watermarks.py rotate`.
    if getattr(a, "cid", "") and not a.override:
        try:
            if str(HERE) not in sys.path:
                sys.path.insert(0, str(HERE))
            import context_watermarks as _cw_gq
            _ev = _cw_gq.evaluate_cid_watermark(
                str(a.cid).strip(),
                qdir=QUEUE_DIR,
                role_hint="direction" if getattr(a, "lane", "") else None,
            )
            _cur_tok = _ev.get("tokens")
            _soft_tok = int(_ev["soft"])
            _hard_tok = int(cfg.get("context_hard_tokens") or _ev["hard"])
            _role_tag = _ev.get("role", "direction")
            _target_name = getattr(a, "lane", "") or _ev.get("target") or _role_tag
            if _cur_tok is not None and _cur_tok >= _hard_tok:
                print(
                    f"GPUQ_CONTEXT_OVER_HARD_CAP cid={str(a.cid)[:8]} role={_role_tag} tokens={_cur_tok:,d}>={_hard_tok:,d}: "
                    "当前对话上下文已达本角色硬换窗水位，已拒绝新增 GPU 提交（等待/收果/查询不受限）。"
                    f"请先写 ≤2KB 交接单，再运行 `python -X utf8 C:\\Users\\33539\\Desktop\\auto\\offline-queue\\context_watermarks.py rotate --role {_role_tag} --target {_target_name} --from-cid {str(a.cid).strip()} --handover <交接单路径>` "
                    "待 ROTATE_READY 后交接退出；紧急收尾可加 --override \"rotating\"。",
                    file=sys.stderr,
                )
                return 5
            if _cur_tok is not None and _cur_tok >= _soft_tok:
                print(
                    f"GPUQ_CONTEXT_SOFT_ROTATE_HINT cid={str(a.cid)[:8]} role={_role_tag} tokens={_cur_tok:,d}>={_soft_tok:,d} (hard={_hard_tok:,d}): "
                    f"本单已放行不中断实验；建议本批提交后趁等待前执行 `context_watermarks.py rotate --role {_role_tag} --target {_target_name} --handover <交接单>` 无缝自旋接班。",
                    file=sys.stderr,
                )
        except Exception:
            pass
    if a.node != "auto" and needs:
        ok_cap, reason = check_needs(a.node, needs, cfg)
        if not ok_cap:
            print(f"GPUQ_NODE_LACKS {a.node} {reason}", file=sys.stderr)
            return 2
    if stage == "probe" and not a.override:
        version_key = plan_version or task_name
        reached, seen_cnt = _probe_cap_reached(load()["tasks"], a.topic, version_key, cfg)
        if reached:
            print(f"GPUQ_PROBE_CAP topic={a.topic} versions={seen_cnt}>={cfg['probe_versions_max']}: "
                  "Stage-0 正式版本已到上限。先核对是不是基准地板/天花板（换任务或止损）；"
                  "确需再跑，征得 idea 总管同意后加 --override \"理由\"。基础设施失败请用 retry，不计入版本。",
                  file=sys.stderr)
            return 4

    if not a.no_check:
        # Preflight and argument check now (same strict preflight run_remote_experiment does), so a broken
        # task fails at the lane instead of after waiting in the queue. Dry-run never touches the network.
        chk = subprocess.run([sys.executable, "-X", "utf8", str(RRE), *argv, "--node", "4090-A", "--dry-run"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env=_explore_env(), cwd=str(REPO_ROOT), timeout=600)
        if chk.returncode != 0:
            print("GPUQ_CHECK_FAILED (run_remote_experiment --dry-run):", file=sys.stderr)
            print((chk.stdout + chk.stderr)[-3000:], file=sys.stderr)
            return 2

    def add(d):
        if _general_gpt_key(a.lane, a.topic, task_name):
            originals = [t for t in d["tasks"] if t.get("argv_task") == task_name]
            if originals:
                original = originals[0]
                exact = (len(originals) == 1 and _general_gpt_task(original) and original["argv"] == argv
                         and original.get("stage") == stage and original.get("est_gpuh") == a.est_gpuh)
                return ("ALREADY_QUEUED" if exact else "GENERAL_TASK_CONFLICT", original)
        if stage == "probe" and not a.override:
            version_key = plan_version or task_name
            reached_in_lock, seen_cnt_in_lock = _probe_cap_reached(d["tasks"], a.topic, version_key, cfg)
            if reached_in_lock:
                return ("PROBE_CAP", {"seen": seen_cnt_in_lock})
        for t in d["tasks"]:
            if t.get("argv_task") == task_name and t["status"] not in TERMINAL:
                if t["argv"] == argv:
                    return ("ALREADY_QUEUED", t)
                return ("TASK_NAME_BUSY", t)
        tid = f"T{d['next']:04d}"
        d["next"] += 1
        t = dict(id=tid, status="pending", lane=a.lane, cid=a.cid, topic=a.topic, stage=stage,
                 plan_version=plan_version, suite=suite, substage=substage,
                 priority=int(a.priority), est_gpuh=a.est_gpuh, vram_mib=vram, node_pref=a.node,
                 same_node_as=a.same_node_as or "", share_ok=share_ok, timing_exclusive=timing_exclusive,
                 needs=needs, override=a.override or "",
                 argv=argv, argv_task=task_name, node="", runner_pid=None, attempts=0,
                 created_at=_now(), started_at=None, ended_at=None, rc=None, note=a.note or "",
                 attempt_records=[], history=[])
        d["tasks"].append(t)
        return ("QUEUED", t)

    tag, t = mutate(add)
    if tag == "PROBE_CAP":
        print(f"GPUQ_PROBE_CAP topic={a.topic} versions={t['seen']}>={cfg['probe_versions_max']}: "
              "Stage-0 正式版本已到上限（锁内复核）。", file=sys.stderr)
        return 4
    print(f"GPUQ_{tag} id={t['id']} status={t['status']} lane={t['lane']} topic={t['topic']} "
          f"priority={t['priority']} node_pref={t['node_pref']}")
    if tag == "TASK_NAME_BUSY":
        print("  same --task already queued with different args; cancel it or use a new --task", file=sys.stderr)
        return 3
    if tag == "GENERAL_TASK_CONFLICT":
        print("  general execution key already exists; reconcile the original task ID", file=sys.stderr)
        return 3
    if _general_gpt_task(t):
        print(f"  wait: python -X utf8 {HERE / 'gpu_queue.py'} wait --id {t['id']}")
        return 0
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
    """--id: one task. --lane: wake on any unconsumed terminal task of the lane (persisted in lane_cursors.json
    by task_id#attempt, eliminating missed wakes between waits/mail/rotations), or on unread mail for the lane."""
    if not a.id and not a.lane:
        print("GPUQ_BAD_ARGS: wait needs --id or --lane", file=sys.stderr)
        return 2
    deadline = _now() + a.timeout
    manual_ack = bool(getattr(a, "manual_ack", False))
    mail_err_streak = 0
    next_mail_try = 0.0
    while True:
        if a.id:
            t = _find(load(), a.id)
            if t["status"] in TERMINAL:
                print(_final_line(t))
                return 0 if t["status"] == "done" else 1
        else:
            ts = load()["tasks"]
            ended = unconsumed_for_lane(a.lane, ts)
            if ended:
                keys = [task_event_key(t) for t in ended]
                for t in ended:
                    print(_final_line(t))
                live = [t for t in ts if t["lane"] == a.lane and t["status"] not in TERMINAL]
                print(f"GPUQ_UNCONSUMED lane={a.lane} keys={','.join(keys)} ack_mode={'manual' if manual_ack else 'auto'}")
                print(f"GPUQ_LANE {a.lane} still_open={len(live)} " + " ".join(f"{t['id']}:{t['status']}" for t in live))
                if not manual_ack:
                    ack_lane_keys(a.lane, keys)
                return 0
            if not a.no_mail and _now() >= next_mail_try:
                try:
                    sys.path.insert(0, str(HERE))
                    import ar_mail  # noqa: PLC0415
                    unread = ar_mail.inbox(a.lane, qdir=QUEUE_DIR)
                    mail_err_streak = 0
                except Exception as exc:  # noqa: BLE001 - report & backoff instead of silently treating as empty
                    unread = []
                    mail_err_streak += 1
                    backoff = min(300.0, max(float(a.interval), 2.0 ** min(mail_err_streak, 7)))
                    next_mail_try = _now() + backoff
                    print(f"GPUQ_MAIL_ERR lane={a.lane} streak={mail_err_streak} retry_in={backoff:.0f}s "
                          f"err={type(exc).__name__}: {exc}", file=sys.stderr)
                    if getattr(a, "fail_on_mail_err", False) and mail_err_streak >= 1:
                        return 6
                if unread:
                    print(f"GPUQ_LANE_MAIL {a.lane} unread={len(unread)} "
                          + " | ".join(f"{m.get('id')} {m.get('from')}: {str(m.get('subject'))[:60]}" for m in unread[:5]))
                    return 5
        if _now() >= deadline:
            # Final reconciliation pass before declaring timeout
            if a.lane:
                ts = load()["tasks"]
                ended = unconsumed_for_lane(a.lane, ts)
                if ended:
                    keys = [task_event_key(t) for t in ended]
                    for t in ended:
                        print(_final_line(t))
                    print(f"GPUQ_UNCONSUMED lane={a.lane} keys={','.join(keys)} ack_mode={'manual' if manual_ack else 'auto'}")
                    if not manual_ack:
                        ack_lane_keys(a.lane, keys)
                    return 0
            print(f"GPUQ_WAIT_TIMEOUT {'id=' + a.id if a.id else 'lane=' + a.lane}")
            return 3
        time.sleep(min(a.interval, max(0.05, deadline - _now())))


def cmd_ack_lane(a) -> int:
    keys = [x.strip() for x in (a.keys or "").split(",") if x.strip()]
    if not keys:
        print("GPUQ_BAD_ARGS: ack-lane requires --keys T0001#1,...", file=sys.stderr)
        return 2
    added = ack_lane_keys(a.lane, keys)
    print(f"GPUQ_LANE_ACKED lane={a.lane} added={','.join(added) or '-'} requested={','.join(keys)}")
    return 0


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
    for ln in status_lines(d, check_stall=False)[0]:
        print(ln)
    for t in rows:
        print(_line(t, now))
    return 0


def _stop_remote(t: dict) -> tuple[bool, str]:
    """Structured remote stop for a task's .pending reservation.

    Returns (confirmed_stopped, note). Only returns confirmed_stopped=True when the task was provably never
    dispatched or the remote node explicitly confirmed process termination with exit code 0 and 'STOPPED' (P0-1b).
    """
    lj = _local_json(t["argv"])
    pend = lj.with_name(lj.name + ".pending") if lj else None
    if not pend or not pend.exists():
        never_dispatched = (
            int(t.get("attempts") or 0) == 0
            and not (t.get("node") or "").strip()
            and not (t.get("resume_attempt") or "").strip()
        )
        if never_dispatched:
            return True, "never dispatched (no remote reservation)"
        return False, "missing remote reservation after prior dispatch; reconcile required"
    try:
        st = json.loads(pend.read_text(encoding="utf-8"))
        if not isinstance(st, dict):
            raise ValueError("reservation not a JSON object")
    except (OSError, ValueError):
        return False, f"unreadable reservation {pend}"
    node, pid, job = st.get("node"), st.get("pid"), st.get("job")
    try:
        if node in G1_NODES and job:
            r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "colab_remote.py"), "cancel", "--job-id", job],
                               capture_output=True, text=True, env=_explore_env(), timeout=120)
            return False, f"g1 cancel requested job={job} rc={r.returncode} (awaiting remote terminal confirmation)"
        if node == "l40s-1":
            return False, f"l40s job={job}: cancel requested (verify l40s terminal state in queue before reuse)"
        if node and isinstance(pid, int) and pid > 0:
            # Send SIGTERM to wrapper so its signal handler cleanly kills the child process group; wait up to 5s,
            # then verify BOTH wrapper pid AND entire process group (and .done cleanup_confirmed if written) are clean.
            rdir_q = shlex.quote(str(st.get("rdir") or ""))
            att_q = shlex.quote(str(st.get("attempt") or ""))
            remote_stop_sh = (
                f"kill -TERM {pid} 2>/dev/null; "
                f"for i in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || break; sleep 1; done; "
                f"if kill -0 {pid} 2>/dev/null || kill -0 -{pid} 2>/dev/null; then echo ALIVE; exit 0; fi; "
                f"if [ -n {rdir_q} ] && [ -f {rdir_q}/.done ]; then "
                f"python3 -c \"import json,sys; v=json.load(open(sys.argv[1])); "
                f"ok=(isinstance(v,list) and v and v[0]==sys.argv[2] and (len(v)<4 or bool(v[3]))); "
                f"print('STOPPED' if ok else 'CLEANUP_UNCONFIRMED')\" {rdir_q}/.done {att_q} 2>/dev/null || echo CLEANUP_UNCONFIRMED; "
                f"else echo STOPPED; fi"
            )
            r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                                node, remote_stop_sh],
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                               capture_output=True, text=True, timeout=40)
            out_lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
            last_tok = out_lines[-1] if out_lines else ""
            if r.returncode == 0 and last_tok == "STOPPED":
                return True, f"ssh {node} kill {pid}: STOPPED"
            detail = (r.stdout.strip() or r.stderr.strip())[:80]
            return False, f"ssh {node} kill {pid} unconfirmed rc={r.returncode}: {detail or 'no output'}"
    except Exception as exc:  # noqa: BLE001 - report, never crash the monitor
        return False, f"remote stop failed: {type(exc).__name__}"
    return False, f"reservation without remote pid ({pend})"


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
    lj0 = _local_json(t0.get("argv") or [])
    pend0 = lj0.with_name(lj0.name + ".pending") if lj0 else None
    has_pend0 = bool(pend0 and pend0.exists())
    persisted_job_id = str(t0.get("remote_job_id") or "").strip()
    if has_pend0:
        try:
            st0 = json.loads(pend0.read_text(encoding="utf-8"))
            if isinstance(st0, dict) and st0.get("job"):
                persisted_job_id = str(st0.get("job")).strip()
        except (OSError, ValueError):
            pass
    had_remote_work = bool(
        t0["status"] == "running"
        or has_pend0
        or (t0.get("resume_attempt") or "").strip()
        or int(t0.get("attempts") or 0) > 0
        or (t0.get("node") or "").strip()
    )
    if t0["status"] == "running":
        _kill_tree(t0.get("runner_pid"))
    if t0["status"] in TERMINAL:
        confirmed_stopped, note = True, "already terminal"
    elif had_remote_work:
        confirmed_stopped, note = _stop_remote(t0)
    else:
        confirmed_stopped, note = True, "never dispatched"

    def fn(d):
        t = _find(d, a.id)
        if t["status"] in TERMINAL:
            return t, "already terminal"
        t["history"].append(dict(at=_now(), ev="cancel", by=a.by, why=a.why, remote=note,
                                 confirmed_stopped=confirmed_stopped, remote_job_id=persisted_job_id or None))
        if persisted_job_id:
            t["remote_job_id"] = persisted_job_id
        t.update(status="cancelled", ended_at=_now(),
                 reconcile_needed=(bool(t.get("reconcile_needed")) or (not confirmed_stopped)),
                 note=f"cancelled by {a.by}: {a.why} {note}".strip())
        return t, "ok"

    t, msg = mutate(fn)
    print(f"GPUQ_CANCEL id={t['id']} {msg} reconcile_needed={t.get('reconcile_needed')} | {t['note']}")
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
    cfg = config()

    def fn(d):
        t = _find(d, a.id)
        if t["status"] != "pending":
            return t, f"only pending tasks move (status={t['status']}); cancel, verify the remote stopped, resubmit"
        lj = _local_json(t["argv"])
        if lj and lj.with_name(lj.name + ".pending").exists():
            return t, "a remote reservation exists: it resumes on its original node only"
        if a.node != "auto" and t.get("needs"):
            ok_cap, reason = check_needs(a.node, t["needs"], cfg)
            if not ok_cap:
                return t, f"GPUQ_NODE_LACKS {a.node} {reason}"
        t["history"].append(dict(at=_now(), ev="move", old=t["node_pref"], new=a.node, by=a.by))
        t["node_pref"] = a.node
        return t, "ok"
    t, msg = mutate(fn)
    print(f"GPUQ_MOVE id={t['id']} node_pref={t['node_pref']} {msg}")
    return 0 if msg == "ok" else 3


def _valid_l40s_reservation(info: object, t: dict) -> tuple[bool, str]:
    if not isinstance(info, dict):
        return False, "reservation mismatch; reconcile before retry"
    if (info.get("node") != "l40s-1"
            or info.get("task") != t.get("argv_task")
            or not {"pid", "job", "request", "rdir", "task"} <= info.keys()
            or not isinstance(info.get("attempt"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", info["attempt"])
            or not isinstance(info.get("job"), str)
            or not re.fullmatch(r"[a-z0-9_]+", info["job"])
            or (info["pid"] is not None and (type(info["pid"]) is not int or info["pid"] <= 0))):
        return False, "reservation mismatch; reconcile before retry"
    prev_resume = t.get("resume_attempt")
    if prev_resume and prev_resume != info["attempt"]:
        return False, "reservation mismatch; reconcile before retry"
    # P1-A: verify against the latest real 32-hex remote_attempt recorded in attempt_records (not only history)
    l40s_attempts = [
        rec.get("remote_attempt")
        for rec in (t.get("attempt_records") or [])
        if isinstance(rec, dict)
        and (not rec.get("node") or rec.get("node") == "l40s-1")
        and isinstance(rec.get("remote_attempt"), str)
        and re.fullmatch(r"[0-9a-f]{32}", rec["remote_attempt"])
    ]
    if l40s_attempts and l40s_attempts[-1] != info["attempt"]:
        return False, "reservation mismatch; reconcile before retry"
    for ev in t.get("history") or []:
        hist_att = ev.get("remote_attempt") or ev.get("resume_attempt")
        if hist_att and hist_att != info["attempt"]:
            return False, "reservation mismatch; reconcile before retry"
    return True, info["attempt"]


def _strip_opt(argv: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == flag:
            i += 2
            continue
        if argv[i].startswith(flag + "="):
            i += 1
            continue
        out.append(argv[i])
        i += 1
    return out


def cmd_reconcile(a) -> int:
    """Clear reconcile_needed on a failed/cancelled task WITHOUT re-queuing it for execution.

    When --drop-pending is passed, acquires run_remote_experiment's exact output lock and verifies
    that the .pending reservation belongs to this exact (task, node, attempt) before deleting it (P0).
    """
    import hashlib
    import tempfile

    def fn(d):
        t = _find(d, a.id)
        if t["status"] not in ("failed", "cancelled"):
            return t, f"only failed/cancelled tasks can be reconciled (status={t['status']})"
        lj = _local_json(t.get("argv") or [])
        pend = lj.with_name(lj.name + ".pending") if lj else None
        if pend and pend.exists():
            if not getattr(a, "drop_pending", False):
                return t, f"reservation still exists ({pend}); verify remote stopped & pass --drop-pending"
            # Acquire the same output file lock used by run_remote_experiment.py to avoid racing an active runner.
            key = hashlib.sha256(os.fsencode(os.path.normcase(str(lj.resolve())))).hexdigest()
            lock_path = Path(tempfile.gettempdir()) / f"auto-research-{key}.lock"
            try:
                with lock_path.open("a+b") as guard:
                    try:
                        if os.name == "nt":
                            import msvcrt
                            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        return t, f"output lock busy ({lj}); active runner owns reservation"
                    try:
                        st = json.loads(pend.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        return t, f"unreadable reservation ({pend}); inspect manually before deleting"
                    if not isinstance(st, dict):
                        return t, "invalid reservation payload; refusing to delete"
                    if st.get("task") != t.get("argv_task"):
                        return t, f"reservation task mismatch ({st.get('task')} != {t.get('argv_task')}); refusing to delete another task's reservation"
                    if t.get("node") and st.get("node") != t.get("node"):
                        return t, f"reservation node mismatch ({st.get('node')} != {t.get('node')}); refusing to delete"
                    if t.get("resume_attempt") and st.get("attempt") != t.get("resume_attempt"):
                        return t, f"reservation attempt mismatch ({st.get('attempt')} != {t.get('resume_attempt')}); refusing to delete"
                    if st.get("job") and not t.get("remote_job_id"):
                        t["remote_job_id"] = str(st.get("job")).strip()
                    pend.unlink(missing_ok=True)
            except OSError as exc:
                return t, f"lock/unlink failed: {type(exc).__name__}"
        t["history"].append(dict(at=_now(), ev="reconcile", by=a.by, note=getattr(a, "note", "") or ""))
        t["reconcile_needed"] = False
        if getattr(a, "note", ""):
            t["note"] = f"{t.get('note', '')} | reconciled by {a.by}: {a.note}".strip(" |")
        return t, "ok"

    t, msg = mutate(fn)
    print(f"GPUQ_RECONCILE id={t['id']} status={t['status']} reconcile_needed={t.get('reconcile_needed')} {msg}")
    return 0 if msg == "ok" else 3


def cmd_retry(a) -> int:
    cfg = config()

    def fn(d):
        t = _find(d, a.id)
        if t["status"] not in ("failed", "cancelled"):
            return t, f"status={t['status']}"
        if _general_gpt_task(t):
            attempt = _general_reservation_attempt(t)
            if not attempt:
                return t, "original general execution reservation is missing or mismatched; reconcile the original ID"
            t["history"].append(dict(at=_now(), ev="retry", by=a.by, bound_resume=True))
            t.update(status="pending", node_pref=t["node"], resume_attempt=attempt, runner_pid=None,
                     rc=None, ended_at=None, started_at=None, reconcile_needed=False, note=f"collection retry by {a.by}")
            return t, "ok"
        if t.get("node_pref") and t["node_pref"] != "auto":
            if t["node_pref"] in BANNED:
                return t, f"GPUQ_BANNED_NODE {t['node_pref']}"
            ok_cap, reason = check_needs(t["node_pref"], t.get("needs") or [], cfg)
            if not ok_cap:
                return t, f"GPUQ_NODE_LACKS {t['node_pref']} {reason}"
        # A retained reservation is a pure collection request for the same remote attempt.
        lj = _local_json(t["argv"])
        reservation = lj.with_name(lj.name + ".pending") if lj else None
        bound_resume_res = False
        if t.get("node") == "l40s-1" and reservation and reservation.exists():
            try:
                info = json.loads(reservation.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return t, "unreadable reservation; reconcile before retry"
            ok_res, val = _valid_l40s_reservation(info, t)
            if not ok_res:
                return t, val
            t["node_pref"] = "l40s-1"
            t["resume_attempt"] = val
            bound_resume_res = True
        elif t.get("node") == "l40s-1" and t.get("resume_attempt"):
            return t, "missing reservation for resume_attempt; reconcile before retry"
        elif reservation and reservation.exists() and t.get("node"):
            try:
                info = json.loads(reservation.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return t, "unreadable reservation; reconcile before retry"
            att = info.get("attempt") if isinstance(info, dict) else ""
            if (isinstance(info, dict) and info.get("node") == t.get("node")
                    and info.get("task") == t.get("argv_task")
                    and isinstance(att, str) and re.fullmatch(r"[0-9a-f]{32}", att)
                    and (not t.get("resume_attempt") or t.get("resume_attempt") == att)):
                t["node_pref"] = t["node"]
                t["resume_attempt"] = att
                bound_resume_res = True
            else:
                return t, "reservation mismatch; reconcile before retry"

        if t.get("reconcile_needed") and not bound_resume_res and not getattr(a, "reconciled", False):
            return t, "reconcile_needed=True: verify remote stopped / clean reservation first, then pass --reconciled"

        # Re-enforce Stage-0 probe version cap in-lock when retry would start a fresh attempt (P1-4c).
        if not bound_resume_res and t.get("stage") == "probe" and not t.get("override"):
            version_key = t.get("plan_version") or t["argv_task"]
            reached, seen_cnt = _probe_cap_reached(d["tasks"], t["topic"], version_key, cfg, exclude_tid=t["id"])
            if reached:
                return t, f"GPUQ_PROBE_CAP topic={t['topic']} versions={seen_cnt}>={cfg['probe_versions_max']}: retry blocked"

        t["history"].append(dict(at=_now(), ev="retry", by=a.by, bound_resume=bound_resume_res, reconciled=bool(getattr(a, "reconciled", False))))
        if not bound_resume_res and lj and not lj.with_name(lj.name + ".pending").exists():
            t.pop("resume_attempt", None)
        t.update(status="pending", runner_pid=None, rc=None, ended_at=None, started_at=None,
                 reconcile_needed=False, note=f"manual retry by {a.by}")
        return t, "ok"
    t, msg = mutate(fn)
    print(f"GPUQ_RETRY id={t['id']} {msg}")
    return 0 if msg == "ok" else 3


# ---------------------------------------------------------------- runner (one per task, detached)

def cmd_run(a) -> int:
    t = _find(load(), a.id)
    if t["status"] != "running" or t.get("run_token") != a.token:
        return 1
    cfg = config()
    logs = QUEUE_DIR / LOG_DIR
    logs.mkdir(parents=True, exist_ok=True)
    alive = logs / f"{t['id']}.alive"
    # Fail closed if a queued task violates timing-exclusive vs share-ok parity (guards legacy queue entries, P1-4a).
    if t.get("timing_exclusive") and (t.get("share_ok") or "--share-ok" in (t.get("argv") or [])):
        def _abort_timing_conflict(d):
            x = _find(d, t["id"])
            if x["status"] != "running" or x.get("run_token") != a.token:
                return False
            x["history"].append(dict(at=_now(), ev="failed", node=t["node"], rc=2, note="timing_share_conflict"))
            x.update(status="failed", rc=2, ended_at=_now(), runner_pid=None, reconcile_needed=False,
                     note="timing_exclusive conflicts with share_ok; refusing shared execution")
            return True
        return 2 if mutate(_abort_timing_conflict) else 1
    # Refuse an unbound general-execution retry before starting any runner.
    if _general_gpt_task(t):
        bound = t.get("resume_attempt")
        pending = _general_pending_file(t)
        safe = (bool(bound) and bound == _general_reservation_attempt(t)) or (
            not bound and t.get("attempts") == 1 and pending is not None and not os.path.lexists(pending)
            and not os.path.lexists(_local_json(t["argv"])))
        if not safe:
            def reject(dd):
                row = _find(dd, a.id)
                if row["status"] == "running" and row.get("run_token") == a.token:
                    _general_hold(row, "original general execution reservation is missing or mismatched")
            mutate(reject)
            return 2
    # Fail closed if an L40S collection retry lost or mutated its .pending receipt before execution.
    elif t.get("node") == "l40s-1" and t.get("resume_attempt"):
        lj_pre = _local_json(t["argv"])
        res_pre = lj_pre.with_name(lj_pre.name + ".pending") if lj_pre else None
        ok_pre = False
        if res_pre and res_pre.exists():
            try:
                ok_pre, _ = _valid_l40s_reservation(json.loads(res_pre.read_text(encoding="utf-8")), t)
            except (OSError, ValueError):
                ok_pre = False
        if not ok_pre:
            def _abort_res(d):
                x = _find(d, t["id"])
                if x["status"] != "running" or x.get("run_token") != a.token:
                    return False
                x["history"].append(dict(at=_now(), ev="failed", node=t["node"], rc=2, note="reservation_lost"))
                x.update(status="failed", rc=2, ended_at=_now(), runner_pid=None, reconcile_needed=True,
                         note="missing/mismatched reservation for resume_attempt; reconcile before retry")
                return True
            return 2 if mutate(_abort_res) else 1
    argv = [sys.executable, "-X", "utf8", str(RRE), *t["argv"], "--node", t["node"]]
    if t.get("resume_attempt"):
        argv.extend(["--resume-attempt", t["resume_attempt"]])
    if t["node"] == "l40s-1":
        if t.get("timing_exclusive"):
            argv = _strip_opt(argv, "--l40s-resource")
            argv.extend(["--l40s-resource", "exclusive"])
        elif t.get("share_ok") and "--share-ok" not in argv:
            argv.append("--share-ok")
    log_path = logs / f"{t['id']}.log"
    with open(log_path, "ab") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {t['attempts']} node={t['node']}\n".encode())
        log.write((shlex.join(argv) + "\n").encode("utf-8", "replace"))
        log.flush()
        log_start = log.tell()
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
    pend_file = lj.with_name(lj.name + ".pending") if lj else None
    still_remote = bool(pend_file and pend_file.exists())
    remote_attempt = _pending_attempt(pend_file) if still_remote else ""
    confirmed_terminal_attempt = ""
    bound_resume = t.get("resume_attempt") or ""
    if rc == 1 and not still_remote and bound_resume:
        try:
            with open(log_path, "rb") as rf:
                rf.seek(log_start)
                attempt_out = rf.read().decode("utf-8", "replace")
            marker = f"REMOTE_JOB_TERMINAL_RELEASED node={t['node']} attempt={bound_resume} "
            if any(ln.startswith(marker) for ln in attempt_out.splitlines()):
                confirmed_terminal_attempt = bound_resume
        except OSError:
            confirmed_terminal_attempt = ""
    t_end = _now()

    def fn(d):
        x = _find(d, a.id)
        if x["status"] != "running" or x.get("run_token") != a.token:
            return x  # cancelled or taken over meanwhile
        x["rc"] = rc
        x["history"].append(dict(at=t_end, ev="exit", rc=rc, node=x["node"], remote_pending=still_remote))
        # P1-05: record per-attempt timing separately (deduplicatable by remote_attempt).
        recs = x.setdefault("attempt_records", [])
        t_start = float(x.get("started_at") or t_end)
        wall_s = max(0.0, t_end - t_start)
        recs.append({
            "attempt": int(x.get("attempts") or 1),
            "remote_attempt": remote_attempt or f"{x['id']}-a{x.get('attempts')}",
            "node": x["node"],
            "stage": x.get("stage", ""),
            "plan_version": x.get("plan_version") or x.get("argv_task", ""),
            "started_at": t_start,
            "ended_at": t_end,
            "wall_s": round(wall_s, 3),
            "queue_s": round(max(0.0, t_start - float(x.get("created_at") or t_start)), 3) if int(x.get("attempts") or 1) == 1 else 0.0,
            "rc": rc,
            "resumed": bool(still_remote),
            "cost_source": "queue_wall_clock",
        })
        if rc == 0:
            x.pop("resume_attempt", None)
            x.update(status="done", ended_at=t_end, runner_pid=None, result_sha256=_file_sha256(lj))
        elif (rc in (1, 3) and remote_attempt
              and (_general_reservation_attempt(x) == remote_attempt if _general_gpt_task(x)
                   else x["attempts"] < cfg["max_attempts"])
              and (not x.get("resume_attempt") or x["resume_attempt"] == remote_attempt)):
            # Remote job still owns the reservation (e.g. max-wait hit): requeue on the same node; the next run
            # resumes the same attempt instead of launching a second one.
            x.update(status="pending", node_pref=x["node"], resume_attempt=remote_attempt, runner_pid=None, started_at=None,
                     note=f"remote still running, auto-resume #{x['attempts'] + 1} on {x['node']}")
        else:
            cur_resume = x.get("resume_attempt") or ""
            if cur_resume and not still_remote and confirmed_terminal_attempt == cur_resume:
                # Confirmed terminal exit where _harvest verified terminal=True, unlinked .pending, and emitted marker.
                x.pop("resume_attempt", None)
                need_recon = False
            else:
                # Preserve resume_attempt and require reconciliation whenever reservation remains OR a bound
                # resume failed without confirmed _harvest terminal release for this exact attempt.
                need_recon = bool(still_remote or cur_resume)
            x.update(status="failed", ended_at=t_end, runner_pid=None, reconcile_needed=need_recon,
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
    """node id -> {state, ok, gpus: {idx: {telemetry_ok, util, used, free, active}}, ...} from local GPU manager."""
    try:
        req = urllib.request.Request(GPU_MANAGER_URL)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=8) as r:
            data = json.load(r)
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for n in data.get("nodes", []):
        gpus_raw = ((n.get("data") or {}).get("gpus") or [])
        gpu_map: dict[int, dict] = {}
        for g in gpus_raw:
            try:
                idx = int(g.get("index"))
            except (TypeError, ValueError):
                continue
            u_raw, used_raw, free_raw = g.get("utilization"), g.get("memory_used_mib"), g.get("memory_free_mib")
            telemetry_ok = (u_raw is not None and used_raw is not None and free_raw is not None)
            gpu_map[idx] = dict(
                telemetry_ok=telemetry_ok,
                util=float(u_raw or 0),
                used=float(used_raw or 0),
                free=float(free_raw or 0),
                active=[x.get("task") or x.get("task_name") or str(x) for x in (g.get("active_tasks") or [])],
            )
        g0 = gpu_map.get(0)
        if not g0:
            out[n.get("id")] = dict(state=n.get("state"), ok=False, gpus=gpu_map)
            continue
        out[n.get("id")] = dict(
            state=n.get("state"),
            ok=n.get("state") == "online",
            gpus=gpu_map,
            **g0,
        )
    return out


class _Pool:
    def __init__(self, d: dict, cfg: dict):
        self.cfg = cfg
        self.gm = _gpu_overview()
        self.all_tasks = list(d["tasks"])
        self.running = [t for t in d["tasks"] if t["status"] == "running"]
        self._l40s = None
        self._remote = None
        self.events: list[str] = []

    def on_node(self, node: str) -> list[dict]:
        return [t for t in self.running if t["node"] == node]

    def capable(self, node: str, t: dict) -> bool:
        ok, _ = check_needs(node, t.get("needs") or [], self.cfg)
        return ok

    def l40s_ok(self) -> bool:
        if self.on_node("l40s-1"):
            return False
        if any(t["node"] == "l40s-1" and _now() - (t["started_at"] or 0) < self.cfg["l40s_settle_s"] for t in self.running):
            return False
        if self._l40s is None:
            try:
                sys.path.insert(0, str(HERE))
                import wait_job_done as w  # noqa: PLC0415
                live = w.l40s_live_counts()
                self._l40s = bool(live and live["daemon_alive"] and live["running"] == 0 and live["pending"] == 0)
            except Exception:  # noqa: BLE001
                self._l40s = False
        return self._l40s

    def ssh_ok(self, node: str, t: dict) -> bool:
        node_info = self.gm.get(node)
        if not node_info or not node_info.get("ok") or node in BANNED or not self.capable(node, t):
            return False
        # Inspect telemetry for the ACTUAL requested GPU index (default 0), never silently substitute GPU 0 (P1-4a).
        try:
            req_gpu = int(_opt(t.get("argv") or [], "--gpu") or "0")
        except ValueError:
            return False
        gpus_map = node_info.get("gpus")
        if isinstance(gpus_map, dict):
            g = gpus_map.get(req_gpu)
            if not g:
                return False
        elif req_gpu == 0:
            g = node_info
        else:
            return False
        mine = [x for x in self.on_node(node) if int(_opt(x.get("argv") or [], "--gpu") or "0") == req_gpu]
        mine_names = {x.get("argv_task", "") for x in mine}
        foreign = [x for x in g["active"] if not any(n and n in x for n in mine_names)]
        base_idle_used = float(self.cfg.get("idle_used_mib", 2500))
        is_timing = bool(t.get("timing_exclusive"))
        # Strict exclusive guard for wall-clock timing tasks: require live telemetry, <=5% util, and hard <=2500 MiB (P1-4a).
        if is_timing:
            if t.get("share_ok") or "--share-ok" in (t.get("argv") or []):
                return False
            if not g.get("telemetry_ok", False):
                return False
            node_used_cap = min(2500.0, base_idle_used)
            util_cap = min(5.0, float(self.cfg["idle_util_pct"]))
            free_margin = 1024
        else:
            node_used_cap = max(
                base_idle_used,
                float((self.cfg.get("node_idle_used_mib") or {}).get(node, 0)),
            )
            util_cap = float(self.cfg["idle_util_pct"])
            free_margin = 2048 if node_used_cap > base_idle_used else 1024
        if not mine:
            return (not foreign and g["util"] <= util_cap and g["used"] <= node_used_cap
                    and g["free"] >= t["vram_mib"] + free_margin)
        # 合跑：双方都 share_ok 且非计时独占、未超上限、算力与显存仍有余量（AGENTS §3 / P0-02）
        if t.get("timing_exclusive") or any(x.get("timing_exclusive") for x in mine):
            return False
        fresh = sum(x["vram_mib"] for x in mine if _now() - (x["started_at"] or 0) < 300)
        return (bool(t.get("share_ok")) and all(bool(x.get("share_ok")) for x in mine) and not foreign
                and len(mine) < self.cfg["share_max_tasks"] and g["util"] <= self.cfg["share_max_util_pct"]
                and g["free"] - fresh >= t["vram_mib"] + 2048)

    def _probe_remote(self) -> dict:
        if self._remote is None:
            self._remote = {"colab": False, "boden": 999, "boden_ids": set(), "boden_done_ids": set(), "g1": False}
            try:
                sys.path.insert(0, str(HERE))
                import run_remote_experiment as rre  # noqa: PLC0415
                if rre.COLAB_GRABBER_CLI.is_file():
                    r = subprocess.run([sys.executable, "-X", "utf8", str(rre.COLAB_GRABBER_CLI), "--daemon-status"],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6)
                    if r.returncode == 0:
                        cb = json.loads(r.stdout)
                        # P1-07: require BOTH CDP online AND active schedulable runtime (not CDP-only).
                        self._remote["colab"] = bool(cb.get("cdp_online") and cb.get("connected", True)
                                                     and cb.get("schedulable_idle")
                                                     and not cb.get("active_background_job"))
            except Exception:  # noqa: BLE001
                pass
            try:
                import colab_remote as g1  # noqa: PLC0415
                st = g1.query_remote_status(REPO_ROOT, "origin", timeout=10, inspect_in_flight=True)
                self._remote["boden"] = int(st.get("boden_in_flight_count", 999))
                self._remote["boden_ids"] = {
                    str(e.get("job_id"))
                    for e in (st.get("in_flight") or [])
                    if isinstance(e, dict) and e.get("job_id")
                    and e.get("requested_gpu") in ("boden-4090d", "unknown")
                }
                self._remote["boden_done_ids"] = {
                    str(j.get("job_id") if isinstance(j, dict) else j)
                    for j in ((st.get("ready") or []) + (st.get("orphan_results") or []) + (st.get("cancelled") or []))
                    if (j.get("job_id") if isinstance(j, dict) else j)
                }
                self._remote["g1"] = bool(st.get("executor_ready", True))
            except Exception:  # noqa: BLE001
                pass
        return self._remote

    def _boden_has_capacity(self) -> bool:
        rem = self._probe_remote()
        if not rem.get("g1"):
            return False
        remote_ids = set(rem.get("boden_ids") or ())
        done_ids = set(rem.get("boden_done_ids") or ())
        # Include running Boden tasks AND cancelled/failed Boden tasks whose remote terminal branch has NOT yet landed.
        # Only release a cancelled/failed slot when we have a verified job_id matching remote ready/orphan_results
        # (never drop an unknown-identity or still-exiting cancel solely by a blind timer).
        local_occupants: list[dict] = list(self.on_node("boden-4090d"))
        seen_tids = {row.get("id") for row in local_occupants}
        for row in self.all_tasks:
            if row.get("id") in seen_tids or row.get("node") != "boden-4090d":
                continue
            if row.get("status") in ("cancelled", "failed"):
                lj = _local_json(row.get("argv") or [])
                pend = lj.with_name(lj.name + ".pending") if lj else None
                has_pend = bool(pend and pend.exists())
                if not (row.get("reconcile_needed") is True or has_pend):
                    continue
                job_id = str(row.get("remote_job_id") or "").strip() or None
                if has_pend:
                    try:
                        p_job = json.loads(pend.read_text(encoding="utf-8")).get("job")
                        if p_job:
                            job_id = str(p_job).strip()
                    except (OSError, ValueError):
                        pass
                # Auto-release capacity slot ONLY once remote terminal branch (ready/orphan/cancelled) landed and not in_flight.
                if job_id and job_id in done_ids and job_id not in remote_ids:
                    continue
                local_occupants.append(row)
                seen_tids.add(row.get("id"))
        if len(local_occupants) >= self.cfg["boden_max"]:
            return False
        local_unseen = 0
        seen_unseen_jobs: set[str] = set()
        for row in local_occupants:
            lj = _local_json(row.get("argv") or [])
            pend = lj.with_name(lj.name + ".pending") if lj else None
            job_id = str(row.get("remote_job_id") or "").strip() or None
            if pend and pend.is_file():
                try:
                    p_job = json.loads(pend.read_text(encoding="utf-8")).get("job")
                    if p_job:
                        job_id = str(p_job).strip()
                except (OSError, ValueError):
                    pass
            if job_id and job_id in remote_ids:
                continue
            if job_id:
                if job_id in seen_unseen_jobs:
                    continue
                seen_unseen_jobs.add(job_id)
            # Local task not yet visible in remote git snapshot (or cancelling job hidden from remote in_flight)
            local_unseen += 1
        base_remote = len(remote_ids) if remote_ids else int(rem.get("boden", 999))
        return (base_remote + local_unseen) < self.cfg["boden_max"]

    def remote_candidates(self) -> list[str]:
        """All currently available remote fallback nodes in priority order (so capable() filters across all of them)."""
        rem = self._probe_remote()
        out: list[str] = []
        if rem["colab"] and not self.on_node("colab"):
            out.append("colab")
        if self._boden_has_capacity():
            out.append("boden-4090d")
        if rem["g1"]:
            out.append("colab-g1")
        return out

    def remote(self, t: dict | None = None) -> str | None:
        for cand in self.remote_candidates():
            if t is None or self.capable(cand, t):
                return cand
        return None

    def check_candidate(self, node: str, t: dict, *, explicit: bool = False) -> bool:
        """Unified candidate filter shared by auto, explicit --node, --same-node-as, retry, move (P0-02)."""
        if not node or node in BANNED:
            return False
        if not self.capable(node, t):
            return False
        if node == "l40s-1":
            return True if explicit else self.l40s_ok()
        if node == "boden-4090d":
            return self._boden_has_capacity()
        if node in ("colab", "colab-g1", "colab-g4", "colab-l4", "colab-t4"):
            if node == "colab":
                if self.on_node("colab"):
                    return False
                return bool(self._probe_remote().get("colab"))
            return bool(self._probe_remote().get("g1"))
        return self.ssh_ok(node, t)

    def pick(self, t: dict, d: dict) -> str | None:
        if _general_gpt_task(t) and not _general_first_dispatch(t):
            return t["node"] if _general_reservation_attempt(t) else None
        if t.get("resume_attempt"):
            # Collection needs no idle GPU. The runner verifies the reservation under its output lock.
            node = t.get("node")
            return node if node and node not in BANNED and node == t["node_pref"] else None
        if t.get("same_node_as"):
            ref = next((x for x in d["tasks"] if x["id"] == t["same_node_as"]), None)
            if not ref or not ref.get("node"):
                return None
            want = ref["node"]
            # Locked to the reference node: wait/block if unavailable or incapable, NEVER silently switch nodes.
            return want if self.check_candidate(want, t, explicit=(want == "l40s-1")) else None
        pref = t["node_pref"]
        if pref != "auto":
            return pref if self.check_candidate(pref, t, explicit=True) else None
        for node in self.cfg["order"]:
            if node == "remote":
                r = self.remote(t)
                if r and self.check_candidate(r, t, explicit=False):
                    return r
            elif self.check_candidate(node, t, explicit=False):
                return node
        return None


def dispatch_pass(dry: bool = False) -> list[str]:
    cfg = config()
    events: list[str] = []
    logs = QUEUE_DIR / LOG_DIR

    # 1) reconcile runners that died without recording an exit (crash, reboot, killed dispatcher tree)
    def recon(d):
        for t in d["tasks"]:
            if t["status"] == "pending" and _general_gpt_task(t) and not _general_first_dispatch(t):
                attempt = _general_reservation_attempt(t)
                if attempt:
                    t.update(resume_attempt=attempt, node_pref=t["node"])
                else:
                    _general_hold(t, "original general execution reservation is missing or mismatched")
                    events.append(f"RECONCILED {t['id']} -> failed")
                continue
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
            # P0-03: guard against stale pre-existing JSON at the same path when runner disappears.
            fresh_result = False
            if lj and lj.is_file() and not still_remote:
                try:
                    st_mtime = lj.stat().st_mtime
                    cur_sha = _file_sha256(lj)
                    pre_sha = t.get("pre_existing_sha256") or ""
                    started_at = float(t.get("started_at") or 0)
                    mtime_ok = st_mtime >= started_at - 1.0
                    sha_changed = (not pre_sha) or (cur_sha != pre_sha)
                    meta_ok = True
                    try:
                        payload = json.loads(lj.read_text(encoding="utf-8-sig"))
                        if isinstance(payload, dict):
                            p_task = payload.get("task") or payload.get("argv_task")
                            if p_task and t.get("argv_task") and str(p_task) != str(t["argv_task"]):
                                meta_ok = False
                    except (OSError, ValueError):
                        meta_ok = False
                    fresh_result = bool(mtime_ok and sha_changed and meta_ok and cur_sha)
                except OSError:
                    fresh_result = False
            is_general = _general_gpt_task(t)
            if fresh_result and (not is_general or _general_harvest_logged(t, logs / f"{t['id']}.log", cur_sha)):
                t.update(status="done", ended_at=_now(), runner_pid=None, result_sha256=cur_sha,
                         note="runner lost after verified fresh result landed")
                if is_general:
                    t.pop("resume_attempt", None)
                    t["reconcile_needed"] = False
            elif is_general:
                attempt = _general_reservation_attempt(t)
                if attempt:
                    t.update(status="pending", node_pref=t["node"], runner_pid=None, started_at=None,
                             resume_attempt=attempt, note="runner lost; collecting the original remote attempt")
                else:
                    _general_hold(t, "runner lost without the original reservation or verified result")
            elif still_remote and t["attempts"] < cfg["max_attempts"]:
                # Remote reservation exists: resume same remote attempt on its original node only.
                res_att = t.get("resume_attempt") or _pending_attempt(lj.with_name(lj.name + ".pending"))
                if res_att and re.fullmatch(r"[0-9a-f]{32}", res_att):
                    t.update(status="pending", node_pref=t["node"], runner_pid=None, started_at=None,
                             resume_attempt=res_att,
                             note="runner lost; auto-requeued (resumes the same remote attempt)")
                else:
                    t.update(status="failed", ended_at=_now(), runner_pid=None, reconcile_needed=True,
                             note="runner lost with unreadable/disappeared reservation attempt; reconcile required before retry")
            elif not still_remote and lj and lj.is_file() and not fresh_result:
                # Stale file found at output path without fresh match: never falsely mark done, isolate for reconciliation.
                t.update(status="failed", ended_at=_now(), runner_pid=None, reconcile_needed=True,
                         note="runner lost with stale/unmatched local json; reconcile required before retry")
            elif t["attempts"] < cfg["max_attempts"]:
                t.update(status="pending", node_pref=t["node_pref"],
                         runner_pid=None, started_at=None, note="runner lost; auto-requeued")
            else:
                t.update(status="failed", ended_at=_now(), runner_pid=None, reconcile_needed=still_remote,
                         note="runner lost too often")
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
            if _general_gpt_task(t):
                duplicates = sum(row.get("argv_task") == t["argv_task"] for row in dd["tasks"])
                attempt = _general_reservation_attempt(t)
                if duplicates != 1 or (not _general_first_dispatch(t) and (not attempt or node != t["node"])):
                    _general_hold(t, "duplicate general execution key or original reservation changed before dispatch")
                    return None
                if attempt:
                    t.update(resume_attempt=attempt, node_pref=node)
            lj = _local_json(t["argv"])
            t.update(status="running", node=node, started_at=_now(), attempts=t["attempts"] + 1, runner_pid=-1,
                     run_token=uuid.uuid4().hex, pre_existing_sha256=_file_sha256(lj), reconcile_needed=False)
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

STALL_SAMPLES_FILE = "gpu_stall_samples.json"


def _check_stalled_cpu_wait(run: list[dict], now: float, cfg: dict) -> list[str]:
    """Emit non-blocking GPUQ_TASK_STALLED_CPU_WAIT warnings via local :8765 telemetry (never auto-kills)."""
    import math

    def _finite_float(val, default=None):
        if isinstance(val, bool) or val is None:
            return default
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) else default

    samples_path = QUEUE_DIR / STALL_SAMPLES_FILE
    prev: dict = {}
    if samples_path.is_file():
        try:
            prev_raw = json.loads(samples_path.read_text(encoding="utf-8-sig"))
            if isinstance(prev_raw, dict):
                prev = prev_raw
        except (OSError, ValueError, TypeError):
            prev = {}
    min_run_s = _finite_float(cfg.get("stall_cpu_wait_min_run_s", 600), 600.0)
    confirm_gap_s = _finite_float(cfg.get("stall_cpu_wait_confirm_s", 300), 300.0)
    max_util = _finite_float(cfg.get("stall_cpu_wait_max_util_pct", 2.0), 2.0)
    vram_growth_mib = _finite_float(cfg.get("stall_cpu_wait_vram_growth_mib", 128.0), 128.0)

    gpu_candidates = [
        t for t in run
        if (t.get("vram_mib") or 0) > 0
        and t.get("node") not in (None, "", "l40s-1", "colab", "colab-g1", "boden-4090d")
        and _opt(t.get("argv") or [], "--l40s-resource") != "cpu"
        and _finite_float(t.get("started_at")) is not None
    ]
    if not gpu_candidates:
        if prev:
            try:
                _atomic_write(samples_path, {})
            except OSError:
                pass
        return []

    gm = _gpu_overview()
    if not isinstance(gm, dict) or not gm:
        return []

    next_samples: dict[str, dict] = {}
    alerts: list[str] = []
    for t in gpu_candidates:
        tid = str(t.get("id") or "")
        node = str(t.get("node") or "")
        started_at = _finite_float(t.get("started_at"))
        if started_at is None:
            continue
        run_s = now - started_at
        if run_s < min_run_s:
            continue
        node_info = gm.get(node)
        if not isinstance(node_info, dict) or not node_info.get("ok"):
            continue
        try:
            req_gpu = int(_opt(t.get("argv") or [], "--gpu") or "0")
        except ValueError:
            continue
        gpus_map = node_info.get("gpus")
        g = gpus_map.get(req_gpu) if isinstance(gpus_map, dict) else (node_info if req_gpu == 0 else None)
        if not isinstance(g, dict) or not g.get("telemetry_ok", False):
            continue
        util = _finite_float(g.get("util"))
        used = _finite_float(g.get("used"))
        if util is None or used is None or util > max_util:
            continue
        old = prev.get(tid) if isinstance(prev.get(tid), dict) else None
        old_used = _finite_float(old.get("used_mib")) if old is not None else None
        old_first = _finite_float(old.get("first_at")) if old is not None else None
        if old is None or old_used is None or old_first is None or used > old_used + vram_growth_mib:
            # First observation, corrupt sample, or VRAM still ramping up: record baseline without alerting.
            next_samples[tid] = {"first_at": now, "last_at": now, "used_mib": used, "util": util, "hits": 1}
            continue
        try:
            hits = max(1, int(old.get("hits", 1))) + 1
        except (TypeError, ValueError):
            hits = 2
        next_samples[tid] = {"first_at": old_first, "last_at": now, "used_mib": used, "util": util, "hits": hits}
        if now - old_first >= confirm_gap_s:
            alerts.append(
                f"GPUQ_TASK_STALLED_CPU_WAIT {tid} {t.get('lane')}/{t.get('topic')} @{node}:gpu{req_gpu} "
                f"run={run_s / 60:.0f}m util={util:.0f}% used={used:.0f}MiB idle_span={(now - old_first) / 60:.0f}m "
                "(请查日志确认是否CPU预处理空转，勿盲杀)"
            )
    if next_samples != prev:
        try:
            _atomic_write(samples_path, next_samples)
        except OSError:
            pass
    return alerts


def status_lines(d: dict | None = None, *, check_stall: bool = True) -> tuple[list[str], list[str]]:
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
    # Non-blocking GPU 0%-util idle detection (reuses local :8765 telemetry; NEVER auto-cancels).
    # Requires >=10m runtime AND two consecutive patrol observations (>=5m apart) with util<=2% and no VRAM growth.
    if check_stall:
        alerts.extend(_check_stalled_cpu_wait(run, now, cfg))
    for t in pend:
        if now - t["created_at"] > 6 * 3600:
            alerts.append(f"GPUQ_TASK_STARVING {t['id']} {t['lane']}/{t['topic']} pref={t['node_pref']} "
                          f"{(now - t['created_at']) / 3600:.1f}h")
    for t in fail:
        alerts.append(f"GPUQ_TASK_FAILED {t['id']} {t['lane']}/{t['topic']} @{t['node'] or '-'} ({t.get('note', '')[:60]})")
    # P2-04: actionable operational anomalies (oldest unconsumed terminal, reconcile_needed, stale capabilities, dup attempts)
    cur = load_cursors()
    lanes = sorted({t.get("lane") for t in ts if t.get("lane")})
    oldest_unconsumed: tuple[float, dict] | None = None
    for ln_name in lanes:
        for t in unconsumed_for_lane(ln_name, ts, cur):
            ts_end = float(t.get("ended_at") or t.get("created_at") or now)
            age_s = now - ts_end
            if age_s > 1800 and (oldest_unconsumed is None or age_s > oldest_unconsumed[0]):
                oldest_unconsumed = (age_s, t)
    if oldest_unconsumed is not None:
        age_s, t = oldest_unconsumed
        alerts.append(f"GPUQ_UNCONSUMED_STALE {t['id']}#{t['attempts']} lane={t['lane']} topic={t['topic']} age={age_s / 60:.0f}m")
    for t in ts:
        if t.get("reconcile_needed") and t.get("status") != "done":
            alerts.append(f"GPUQ_RECONCILE_NEEDED {t['id']} lane={t['lane']} topic={t['topic']} ({t.get('note', '')[:60]})")
    # Duplicate active attempts for same (topic, argv_task)
    active_by_task: dict[tuple[str, str], list[str]] = {}
    for t in ts:
        if t.get("status") not in TERMINAL:
            active_by_task.setdefault((t.get("topic", ""), t.get("argv_task", "")), []).append(t["id"])
    for (tp, tk), ids in active_by_task.items():
        if len(ids) > 1:
            alerts.append(f"GPUQ_DUP_ATTEMPT topic={tp} task={tk} ids={','.join(ids)}")
    # Capability staleness check
    stale_days = float(cfg.get("capability_stale_days", 14))
    for n, meta in (cfg.get("node_env") or {}).items():
        if n in BANNED or not isinstance(meta, dict):
            continue
        vat = str(meta.get("verified_at") or "").strip()
        if not vat:
            continue
        try:
            import datetime as _dt
            dt = _dt.datetime.fromisoformat(vat.replace("Z", "+00:00"))
            age_days = (now - dt.timestamp()) / 86400.0
            if age_days > stale_days:
                alerts.append(f"GPUQ_CAP_STALE node={n} verified_at={vat} age={age_days:.0f}d")
        except ValueError:
            alerts.append(f"GPUQ_CAP_STALE node={n} verified_at={vat} (unparseable)")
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
    s.add_argument("--stage", choices=("probe", "tier1", "confirm"), default="probe")
    s.add_argument("--plan-version", default="", help="正式方案版本标识（如 v1/v2）；同版拆套件/0a+0b 不重复扣 Stage-0 额度")
    s.add_argument("--suite", default="", help="基准套件标识（如 metaworld / robosuite）")
    s.add_argument("--substage", default="", help="子阶段标识（如 0a / 0b / tier1 / confirm）")
    s.add_argument("--priority", type=int, default=50, help="越小越先；Stage-0 探针建议 40，Tier-2 确认 30")
    s.add_argument("--est-gpuh", type=float, default=0.0)
    s.add_argument("--vram-mib", type=int, default=6000)
    s.add_argument("--node", default="auto", help="auto（默认）或指定节点")
    s.add_argument("--same-node-as", default="", help="与某任务同卡（G12：同一对比拆成多个任务时用）")
    s.add_argument("--share-ok", action="store_true", help="允许与其他 share_ok 任务合跑（测墙钟/FPS 的禁用）")
    s.add_argument("--timing", action="store_true", help="墙钟/FPS/延迟计时任务：强制独占卡，严禁合跑")
    s.add_argument("--needs", default="", help="任务依赖的包，逗号分隔（robosuite,robomimic,metaworld,mani_skill）；只派到已核实装齐的节点")
    s.add_argument("--override", default="", help="超出 Stage-0 版本上限时的放行理由（须 idea 总管同意）")
    s.add_argument("--no-check", action="store_true", help="跳过入队时的 dry-run 预检")
    s.add_argument("--note", default="")
    s.add_argument("rre_args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_submit)

    s = sp.add_parser("wait", help="零 token 等：--id 等单个任务；--lane 等本线任一未消费终态任务或来信（推荐）")
    s.add_argument("--id", default="")
    s.add_argument("--lane", default="")
    s.add_argument("--no-mail", action="store_true", help="--lane 时不看信箱")
    s.add_argument("--manual-ack", action="store_true", help="不自动确认已消费终态；处理完后调用 ack-lane 确认（崩溃安全）")
    s.add_argument("--fail-on-mail-err", action="store_true", help="信箱异常时直接以退出码 6 返回（默认单报并退避重试）")
    s.add_argument("--timeout", type=int, default=14400)
    s.add_argument("--interval", type=int, default=30)
    s.set_defaults(fn=cmd_wait)

    s = sp.add_parser("ack-lane", help="确认已消费本线终态任务键（如 T0001#1,T0002#1）")
    s.add_argument("--lane", required=True)
    s.add_argument("--keys", required=True)
    s.set_defaults(fn=cmd_ack_lane)

    s = sp.add_parser("list", help="看队列")
    s.add_argument("--all", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_list)

    s = sp.add_parser("status", help="巡检摘要与告警")
    s.set_defaults(fn=cmd_status)

    for name, fn, extra in (("cancel", cmd_cancel, "why"), ("prio", cmd_prio, "priority"),
                            ("move", cmd_move, "node"), ("retry", cmd_retry, "retry"),
                            ("reconcile", cmd_reconcile, "reconcile")):
        s = sp.add_parser(name)
        s.add_argument("--id", required=True)
        s.add_argument("--by", default="monitor")
        if extra == "why":
            s.add_argument("--why", default="")
        elif extra == "priority":
            s.add_argument("--priority", type=int, required=True)
        elif extra == "node":
            s.add_argument("--node", required=True)
        elif extra == "retry":
            s.add_argument("--reconciled", action="store_true", help="显式确认已核实远端停机与清理后重试 reconcile_needed 任务")
        elif extra == "reconcile":
            s.add_argument("--note", default="", help="对账确认备注（仅清除 reconcile_needed，不重新排队）")
            s.add_argument("--drop-pending", action="store_true", help="已核实远端终态后同步移除残留 .pending 文件")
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
    if a.cmd in ("cancel", "prio", "move", "retry", "reconcile", "dispatch") and os.environ.get("AUTO_RESEARCH_MODE") != "explore" \
            and not getattr(a, "dry_run", False):
        print(f"GPUQ_DENIED: {a.cmd} requires AUTO_RESEARCH_MODE=explore", file=sys.stderr)
        return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
