#!/usr/bin/env python3
"""GPT 委托宿主：把 Antigravity 发给 `gpt` 的委托变成一次 `codex exec`，零 token 等单（钱磊 2026-12-18）。

GPT 是 Antigravity 推进实验和交叉审查的工具（docs/GPT_BRIDGE.md）。Codex 对话不能被后台进程唤醒，所以由本宿主
每分钟查一次 `gpt` 信箱（Windows 计划任务 AutoResearch-GPT-Bridge 跑 `gptb_tick.pyw` → `tick`）：
  - 主题以 `[GPT委托]` 开头、--ref 指向 request.md 的信，各起一个独立 worker 进程跑一次 codex exec；
  - worker 结束后核对 `<请求目录>/reply.json`（id 一致、verdict 合法），由宿主代发回执信给委托方并 ack 委托信；
  - 失败重试 1 次；第二次仍失败就写一份 verdict=BLOCKED 的回执寄回，原因写清楚，不静默吞单。
其他信（非委托）留在信箱里，给 GPT 桌面对话或钱磊处理。

  python -X utf8 gpt_bridge_host.py tick            # 计划任务每分钟一轮
  python -X utf8 gpt_bridge_host.py status          # 在跑/已结的委托
配置 `offline-queue\\gpt_bridge.json`（可选）：codex / model / effort / repo / timeout_s / max_parallel / enabled。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ar_mail  # noqa: E402

_ENV_Q = os.environ.get("AUTO_RESEARCH_QUEUE_DIR", "").strip()
QUEUE_DIR = Path(_ENV_Q).resolve() if _ENV_Q else (
    Path(r"C:\Users\33539\Desktop\auto\offline-queue") if Path(r"C:\Users\33539\Desktop\auto\offline-queue").is_dir() else HERE)
REPO = HERE.parents[1] if (HERE.parents[1] / "scripts" / "research_batch.py").is_file() else HERE.parent / "auto-research"
STATE = "gpt_bridge_state.json"
HEARTBEAT = "gpt_bridge.json"
LOGS = "gpt_bridge_logs"
VERDICTS = ("OK", "ISSUES", "BLOCKED", "DONE")
KINDS = ("cross_check", "validate", "branch_run", "analyze")
DEFAULTS = {
    "enabled": True,
    "codex": "",  # 空：用正在运行的 Codex 桌面端自己的 codex.exe（见 resolve_codex）
    "model": "gpt-6.3-astra", "effort": "high",
    # -C 用仓外 auto 目录：它不是 git 仓库，Codex 按其自己的约定读 auto\AGENTS.override.md（GPT 规则，由 Codex 维护）；
    # 仓库与 offline-queue 都在其下，workspace-write 可写。不从仓库根启动，免得忽略 GPT 自己的规则。
    "workdir": str(REPO.parent), "repo": str(REPO), "timeout_s": 6 * 3600, "max_parallel": 2, "max_attempts": 2,
}


def _now() -> float:
    return time.time()


def config() -> dict:
    cfg = dict(DEFAULTS)
    p = QUEUE_DIR / "gpt_bridge.json"
    if p.is_file():
        try:
            cfg.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8-sig")).items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass
    return cfg


def _atomic(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{int(_now() * 1e6)}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (1 + i % 6))
    tmp.unlink(missing_ok=True)
    raise PermissionError(path)


@contextmanager
def _lock(name: str, blocking: bool = True, timeout: float = 30.0):
    p = QUEUE_DIR / name
    fh = open(p, "a+b")
    got, t0 = False, _now()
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


def _state() -> dict:
    p = QUEUE_DIR / STATE
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"jobs": {}}
    except (OSError, ValueError):
        return {"jobs": {}}


def _mutate(fn):
    with _lock("gpt_bridge_state.lock") as got:
        if not got:
            raise SystemExit("GPTB_LOCK_TIMEOUT")
        st = _state()
        out = fn(st)
        _atomic(QUEUE_DIR / STATE, st)
        return out


def _pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- request parsing

def parse_request(path: Path) -> dict:
    """Front matter of request.md (simple `key: value` lines between --- markers) plus the body."""
    text = path.read_text(encoding="utf-8-sig")
    meta: dict = {}
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n?(.*)", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            k, sep, v = line.partition(":")
            if sep:
                meta[k.strip()] = v.split("#", 1)[0].strip()
        body = m.group(2)
    else:
        body = text
    return {"meta": meta, "body": body, "text": text}


def _request_path(msg: dict) -> Path | None:
    for r in msg.get("refs") or []:
        if r.lower().endswith("request.md"):
            p = Path(r)
            p = p if p.is_absolute() else (Path(config()["repo"]) / p)
            return p.resolve()
    return None


def is_request(msg: dict) -> bool:
    return str(msg.get("subject", "")).startswith("[GPT委托]") and _request_path(msg) is not None


# ---------------------------------------------------------------- worker

BRIEF = """这是一份来自 Antigravity 的明确交接（委托）。你是 auto-research 的 GPT 实验与审查执行端，按你自己的规则（AGENTS.override.md）办理。
先进入仓库 {repo}。只做委托范围内的事，遵守其中的 budget_gpuh / allowed / forbidden。

- 委托文件：{req}
- 回执：完成后必须写 `{dir}\\reply.md`（结论在前、证据路径在后）和 `{dir}\\reply.json`：
  {{"id": "{rid}", "kind": "{kind}", "verdict": "OK|ISSUES|BLOCKED|DONE", "summary": "一句话", "findings": [{{"claim": "", "evidence": "路径#行或键", "severity": "fatal|major|minor"}}], "next": [""], "artifacts": [""], "gpuh": 0.0}}
  无 BOM UTF-8。**不要自己发信或 ack**，宿主核对 reply.json 后代为回信。
- 用卡：在设了 AUTO_RESEARCH_MODE=explore 的命令里 `python -X utf8 {q}\\gpu_queue.py submit --lane gpt --topic {topic} [--needs ...] -- <run_remote_experiment 参数>`，
  再前台 `python -X utf8 {q}\\gpu_queue.py wait --id <任务号>` 等结果（不要自己 SSH 挑卡）。说明见 docs/GPU_QUEUE.md。
- 分支实验用 `gpt/{topic}-<短名>` 分支或 `_scratch/gpt/{topic}/`；不推 main，不改台账等级、审稿票和别的线的 state。
- 无法完成时也要写 reply.json，verdict=BLOCKED，summary 写清缺什么。

==== 委托全文 ====
{text}
"""


def resolve_codex(cfg: dict) -> str:
    """The Codex desktop app updates itself into a new WindowsApps version folder (26.1212 -> 26.1215 broke a fixed
    path on 12-19). Use the configured path only if it exists, else the running Codex app's own codex.exe."""
    p = cfg.get("codex") or ""
    if p and Path(p).is_file():
        return p
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "$p=(Get-CimInstance Win32_Process -Filter \"Name='codex.exe'\" | "
                              "Where-Object { $_.ExecutablePath -like '*WindowsApps*' } | Select-Object -First 1).ExecutablePath; "
                              "if (-not $p) { $i=(Get-AppxPackage -Name OpenAI.Codex | Sort-Object Version -Descending | "
                              "Select-Object -First 1).InstallLocation; if ($i) { $p=Join-Path $i 'app\\resources\\codex.exe' } }; $p"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    cache = QUEUE_DIR / "gpt_bridge_codex_path.txt"
    if out and Path(out).is_file():
        try:
            cache.write_text(out, encoding="utf-8")  # remembered for when the desktop app is closed
        except OSError:
            pass
        return out
    try:
        cached = cache.read_text(encoding="utf-8").strip()
    except OSError:
        cached = ""
    return cached if cached and Path(cached).is_file() else p


def cmd_run(a) -> int:
    cfg = config()
    cfg["codex"] = resolve_codex(cfg)
    job = _state()["jobs"].get(a.mail)
    if not job:
        return 2
    req = Path(job["request"])
    d = req.parent
    r = parse_request(req)
    rid = r["meta"].get("id") or d.name
    brief = BRIEF.format(req=req, dir=d, rid=rid, kind=r["meta"].get("kind", "?"), q=QUEUE_DIR, repo=cfg["repo"],
                         topic=r["meta"].get("topic", rid), text=r["text"][:12000])
    logs = QUEUE_DIR / LOGS
    logs.mkdir(parents=True, exist_ok=True)
    argv = [cfg["codex"], "-a", "never", "--search", "exec", "-m", cfg["model"],
            "-c", f'model_reasoning_effort="{cfg["effort"]}"', "-C", cfg["workdir"], "--skip-git-repo-check",
            "--sandbox", "workspace-write", "-c", "sandbox_workspace_write.network_access=true",
            "--add-dir", str(QUEUE_DIR), "--add-dir", cfg["repo"], "--json", "-"]
    env = dict(os.environ, AUTO_RESEARCH_MODE="explore", AUTO_RESEARCH_QUEUE_DIR=str(QUEUE_DIR), PYTHONUTF8="1")
    with open(logs / f"{a.mail}.log", "ab") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {job['attempts']}\n".encode())
        try:
            rc = subprocess.run(argv, input=brief.encode("utf-8"), stdout=log, stderr=subprocess.STDOUT,
                                env=env, timeout=float(cfg["timeout_s"])).returncode
        except subprocess.TimeoutExpired:
            rc = -9
        except OSError as exc:
            log.write(f"codex failed to start: {exc}\n".encode())
            rc = 127
    _finish(a.mail, rc)
    return 0


def _valid_reply(d: Path, rid: str) -> dict | None:
    p = d / "reply.json"
    try:
        rep = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if isinstance(rep, dict) and rep.get("id") == rid and rep.get("verdict") in VERDICTS:
        return rep
    return None


def _finish(mid: str, rc: int) -> None:
    cfg = config()
    job = _state()["jobs"][mid]
    req = Path(job["request"])
    r = parse_request(req)
    rid = r["meta"].get("id") or req.parent.name
    rep = _valid_reply(req.parent, rid)
    if rep is None and job["attempts"] < cfg["max_attempts"]:
        _mutate(lambda st: st["jobs"][mid].update(status="retry", rc=rc, pid=None, not_before=_now() + 300))
        return
    if rep is None:
        rep = {"id": rid, "kind": r["meta"].get("kind", "?"), "verdict": "BLOCKED",
               "summary": f"GPT 宿主：codex exec 两次未产出合法 reply.json（rc={rc}），见 offline-queue\\{LOGS}\\{mid}.log",
               "findings": [], "next": ["检查委托是否写清、预算是否够、codex 登录与额度"], "artifacts": [], "gpuh": 0.0}
        _atomic(req.parent / "reply.json", rep)
        if not (req.parent / "reply.md").is_file():
            (req.parent / "reply.md").write_text(f"# BLOCKED\n\n{rep['summary']}\n", encoding="utf-8")
    to = r["meta"].get("from") or job.get("sender") or "monitor"
    subject = f"[GPT回执][{rep.get('kind', '?')}] {r['meta'].get('topic', rid)} {rep['verdict']}"
    body = f"{rep.get('summary', '')}"[:3500]
    ref = str((req.parent / "reply.md") if (req.parent / "reply.md").is_file() else (req.parent / "reply.json"))
    try:
        ar_mail.send("gpt", to, subject, body, refs=[ref], reply_to=mid, push=False, qdir=QUEUE_DIR)
    except ValueError:  # retired lane or unknown address: route to the monitor instead of dropping
        ar_mail.send("gpt", "monitor", f"{subject}（原收件 {to} 不可达）", body, refs=[ref], reply_to=mid,
                     push=False, qdir=QUEUE_DIR)
    try:
        ar_mail.ack("gpt", [mid], note=f"GPT 宿主已回执 {rep['verdict']}", qdir=QUEUE_DIR)
    except (FileNotFoundError, ValueError):
        pass
    _mutate(lambda st: st["jobs"][mid].update(status="done", verdict=rep["verdict"], rc=rc, pid=None, ended=_now()))


# ---------------------------------------------------------------- tick

def _spawn(mid: str) -> int:
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "run", "--mail", mid]
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
              env=dict(os.environ, AUTO_RESEARCH_QUEUE_DIR=str(QUEUE_DIR)))
    if os.name == "nt":
        base = 0x00000008 | 0x00000200
        try:
            return subprocess.Popen(cmd, creationflags=base | 0x01000000, **kw).pid
        except OSError:
            return subprocess.Popen(cmd, creationflags=base, **kw).pid
    return subprocess.Popen(cmd, start_new_session=True, **kw).pid


def tick(spawn=_spawn) -> list[str]:
    cfg = config()
    events: list[str] = []
    if not cfg["enabled"]:
        return ["DISABLED"]
    try:
        mails = ar_mail.inbox("gpt", qdir=QUEUE_DIR)
    except Exception as exc:  # noqa: BLE001
        return [f"INBOX_ERR {type(exc).__name__}: {exc}"]
    st = _state()
    jobs = st["jobs"]
    # runners that died without finishing (reboot, kill): count as a failed attempt
    for mid, j in list(jobs.items()):
        if j["status"] == "running" and not _pid_alive(j.get("pid")) and _now() - j.get("started", 0) > 60:
            _finish(mid, -1)
            events.append(f"RUNNER_LOST {mid}")
    st = _state()
    jobs = st["jobs"]
    running = sum(1 for j in jobs.values() if j["status"] == "running")
    for m in mails:
        if m.get("corrupt") or not is_request(m):
            continue
        mid = m["id"]
        j = jobs.get(mid)
        if j and (j["status"] in ("running", "done") or (j["status"] == "retry" and _now() < j.get("not_before", 0))):
            continue
        if running >= int(cfg["max_parallel"]):
            break
        req = _request_path(m)
        if not req.is_file():
            ar_mail.send("gpt", m.get("from") or "monitor", f"[GPT回执][?] 委托文件不存在 BLOCKED", str(req)[:300],
                         reply_to=mid, push=False, qdir=QUEUE_DIR)
            ar_mail.ack("gpt", [mid], note="request.md missing", qdir=QUEUE_DIR)
            events.append(f"MISSING_REQUEST {mid}")
            continue

        def start(s, m=m, req=req):
            prev = s["jobs"].get(m["id"], {})
            s["jobs"][m["id"]] = dict(request=str(req), sender=m.get("from", ""), subject=m.get("subject", ""),
                                      status="running", attempts=prev.get("attempts", 0) + 1, started=_now(), pid=-1)
        _mutate(start)
        pid = spawn(mid)
        _mutate(lambda s, mid=mid, pid=pid: s["jobs"][mid].update(pid=pid))
        running += 1
        events.append(f"STARTED {mid} pid={pid}")
    _atomic(QUEUE_DIR / HEARTBEAT, dict(at=_now(), pid=os.getpid(), running=running, events=events[-20:]))
    return events


def status_line() -> str:
    jobs = _state()["jobs"]
    hb = {}
    try:
        hb = json.loads((QUEUE_DIR / HEARTBEAT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    age = _now() - float(hb.get("at", 0)) if hb else None
    run = [k for k, j in jobs.items() if j["status"] == "running"]
    return (f"GPTB | host={'never' if age is None else ('up(%ds)' % age if age < 300 else 'DOWN(%dm)' % (age / 60))} "
            f"running={len(run)} done={sum(1 for j in jobs.values() if j['status'] == 'done')} "
            f"retry={sum(1 for j in jobs.values() if j['status'] == 'retry')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPT 委托宿主（ar_mail gpt 信箱 → codex exec → 回执）")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tick")
    sp.add_parser("status")
    r = sp.add_parser("run")
    r.add_argument("--mail", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(status_line())
        for k, j in _state()["jobs"].items():
            print(f"  [{j['status']:<7}] {k} try={j.get('attempts')} verdict={j.get('verdict', '-')} {j.get('subject', '')[:70]}")
        return 0
    if a.cmd == "run":
        return cmd_run(a)
    with _lock("gpt_bridge.lock", blocking=False) as got:
        if not got:
            return 0
        for e in tick():
            print(f"{time.strftime('%m-%d %H:%M:%S')} {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
