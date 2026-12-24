#!/usr/bin/env python3
"""0-Token 机械运维守护进程（2026-12-21 Token 优化）。

替代 LLM 仓库管理窗 90% 的机械巡检：
1. 幂等补发 review_outbox（--flush-review-outbox）；
2. 运行 wait_job_done.py --full-patrol --compact；
3. 全绿时仅写 auto_monitor_heartbeat.json，零 LLM 唤醒、零 Token 消耗；
4. 有告警时按告警签名做 60 分钟去重冷却，仅在出现新告警或持续恶化时发一封 ≤800 字精简告警信唤醒 monitor。
"""
from __future__ import annotations

import hashlib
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

QUEUE_DIR = HERE
HEARTBEAT = QUEUE_DIR / "auto_monitor_heartbeat.json"
STATE_FILE = QUEUE_DIR / "auto_monitor_state.json"
COOLDOWN_S = 3600.0
URGENT_COOLDOWN_S = 900.0  # Ops/rotation-stall alerts bypass 60m normal cooldown (15m fast-lane)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _load_state() -> dict:
    try:
        if STATE_FILE.is_file():
            d = json.loads(STATE_FILE.read_text(encoding="utf-8-sig"))
            if isinstance(d, dict):
                return d
    except (OSError, ValueError):
        pass
    return {"last_alert_hash": "", "last_alert_at": 0.0, "runs": 0, "alerts_sent": 0}


def _extract_alert_lines(out: str) -> list[str]:
    keys = (
        "HUB_ROTATION_RECOMMENDED",
        "ROTATION_STALLED",
        "UNAUTHORIZED_SCHEDULE",
        "NUDGE_REQUIRED",
        "UNDELIVERED_ALERT_REQUIRED",
        "REVIEW_BACKLOG",
        "REVIEW_QUEUE_BLOCKED",
        "REVIEW_OUTBOX_PENDING",
        "REVIEW_OUTBOX_ERR",
        "GPUQ_DISPATCHER_DOWN",
        "GPUQ_TASK_FAILED",
        "GPUQ_TASK_OVERDUE",
        "GPUQ_TASK_STALLED_CPU_WAIT",
        "GPUQ_TASK_STARVING",
        "GPUQ_UNCONSUMED_STALE",
        "GPUQ_RECONCILE_NEEDED",
        "GPUQ_CAP_STALE",
        "GPUQ_DUP_ATTEMPT",
        "GPUQ_ERR",
        "GPTB_HOST_DOWN",
        "GPTB_CONFIG_ERROR",
        "GPTB_RECONCILE_NEEDED",
        "GPTB_ERR",
        "L40S_DAEMON_DOWN",
        "L40S_IDLE",
        "L40S_UNREADABLE",
        "MAIL_STALE",
        "MAIL_SYNC_ERR",
        "MAIL_ERR",
        "CODEX_REPLACED",
        "CODEX_STALE",
        "BATCH_ERR",
        "DASHBOARD_8768",
        "ERR:",
    )
    alerts: list[str] = []
    for raw in out.splitlines():
        s = raw.strip()
        if not s:
            continue
        if "count=0" in s or "HTTP 200" in s or s.startswith("PATROL_COMPACT_OK"):
            continue
        if any(k in s for k in keys):
            alerts.append(s[:220])
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for a in alerts:
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq[:30]


def _parse_alert_keys(line: str) -> list[tuple[str, str, str]]:
    """Extract per-target (category, target, severity) tuples for dedup without losing new faults or escalations.

    Handles space-separated multi-target lines produced by wait_job_done.py, e.g.:
      HUB_ROTATION_RECOMMENDED count=2 targets=repo_manager(1665c6e7:231k>=220k tokens [HARD]) pipeline_optimizer(dd4c069e:181k>=160k tokens [SOFT]) (rotate ...)
    Volatile counters (n=49, count=2, oldest=530m, 231k, 12s) are stripped per target, while every target's
    stable identity and individual severity (SOFT vs HARD) are preserved.
    """
    s = line.strip()
    cat = s.split()[0] if s else "UNKNOWN"

    def _sev_of(fragment: str) -> str:
        if "[HARD]" in fragment or "DOWN" in cat or "CONFIG_ERROR" in cat or cat.startswith("ERR:"):
            return "HARD"
        if "[SOFT]" in fragment or "BLOCKED" in cat or "FAILED" in cat or "UNAUTHORIZED" in cat:
            return "MEDIUM"
        return "WARN"

    if "targets=" in s:
        after = s.split("targets=", 1)[1]
        # Strip trailing advisory parenthetical note such as " (rotate to fresh window...)" or " (WARNING: ...)"
        after = re.sub(r"\s+\((?:WARNING:|rotate\b|see\b|note\b).*$", "", after).strip()
        items = re.findall(r"([A-Za-z0-9_.:/-]+)\(([^)]*)\)", after)
        if items:
            out: list[tuple[str, str, str]] = []
            for name, detail in items:
                m_cid = re.match(r"([0-9a-fA-F]{6,12})\b", detail.strip())
                stable_tgt = f"{name}:{m_cid.group(1).lower()}" if m_cid else name
                out.append((cat, stable_tgt, _sev_of(detail)))
            return out
        # Fallback if targets= has bare space-separated tokens without parentheses
        bare_tokens = [t for t in after.split() if not t.startswith("(")]
        if bare_tokens:
            return [(cat, re.sub(r":\d+.*$", "", t), _sev_of(s)) for t in bare_tokens]

    if cat == "MAIL_STALE":
        parts = s.split()
        target = parts[1] if len(parts) > 1 else "unknown"
        return [(cat, target, _sev_of(s))]

    if cat == "GPUQ_TASK_STALLED_CPU_WAIT":
        parts = s.split()
        tid = parts[1] if len(parts) > 1 else "unknown"
        node_tok = next((p for p in parts[2:] if p.startswith("@")), "")
        stable_tgt = f"{tid}{node_tok}" if node_tok else tid
        return [(cat, stable_tgt, _sev_of(s))]

    cleaned = re.sub(r"\b(?:n|count|oldest|age|msgs)=\S+", "", s)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?[smhkM]\b", "<V>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return [(cat, cleaned[:80], _sev_of(s))]


def _alert_signature(alert_lines: list[str]) -> tuple[str, list[tuple[str, str, str]]]:
    all_keys: set[tuple[str, str, str]] = set()
    for x in alert_lines:
        all_keys.update(_parse_alert_keys(x))
    keys = sorted(all_keys)
    raw = json.dumps(keys, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16], keys


def _is_urgent_alert(line: str) -> bool:
    s = line.strip()
    urgent_tokens = (
        "ROTATION_STALLED",
        "DASHBOARD_8768",
        "GPUQ_DISPATCHER_DOWN",
        "GPTB_HOST_DOWN",
        "GPTB_CONFIG_ERROR",
        "L40S_DAEMON_DOWN",
        "MAIL_STALE monitor",
        "repo_manager(",
        "pipeline_optimizer(",
    )
    if any(tok in s for tok in urgent_tokens):
        if ("repo_manager(" in s or "pipeline_optimizer(" in s) and "[HARD]" not in s:
            return False
        return True
    return False


def _has_unread_daemon_alert(qdir: Path, prefix: str = "[0-Token守护告警]") -> bool:
    """Return True if monitor inbox already holds an unacked daemon alert with given prefix."""
    try:
        for m in ar_mail.inbox("monitor", qdir=qdir):
            if str(m.get("subject") or "").startswith(prefix):
                return True
    except Exception:
        pass
    return False


def run_once() -> int:
    env = dict(os.environ, AUTO_RESEARCH_MODE="explore", PYTHONUTF8="1")
    wjd = str(QUEUE_DIR / "wait_job_done.py")

    # 1) Idempotent outbox flush (0-token mechanical maintenance)
    try:
        subprocess.run(
            [sys.executable, "-X", "utf8", wjd, "--flush-review-outbox"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=60,
        )
    except Exception:
        pass

    # 2) Compact full patrol
    try:
        p = subprocess.run(
            [sys.executable, "-X", "utf8", wjd, "--full-patrol", "--compact"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=180,
        )
        out = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
        rc = p.returncode
    except Exception as exc:
        out = f"PATROL_EXEC_ERR: {type(exc).__name__}: {exc}"
        rc = 1

    now = time.time()
    st = _load_state()
    st["runs"] = int(st.get("runs", 0)) + 1

    is_ok = (rc == 0) and out.lstrip().startswith("PATROL_COMPACT_OK")
    alert_lines = [] if is_ok else _extract_alert_lines(out)
    # Never silently swallow a non-zero patrol crash/traceback or wipe dedup state when no keyword line matched.
    if (not is_ok) and (not alert_lines):
        tail_line = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), "no output")
        alert_lines = [f"PATROL_CRASH rc={rc}: {tail_line[:180]}"]

    notified = False
    suppressed_reason = ""
    if alert_lines:
        urgent_lines = [ln for ln in alert_lines if _is_urgent_alert(ln) or ln.startswith("PATROL_CRASH")]
        normal_lines = [ln for ln in alert_lines if ln not in urgent_lines]

        # Fast-lane ops/rotation alerts (15m cooldown, isolated from normal 60m dedup)
        if urgent_lines:
            u_sig, u_keys = _alert_signature(urgent_lines)
            u_prev = str(st.get("last_urgent_hash") or "")
            u_elapsed = now - float(st.get("last_urgent_at", 0.0))
            u_same = (u_sig == u_prev)
            if u_same and _has_unread_daemon_alert(QUEUE_DIR, "[0-Token紧急运维告警]"):
                suppressed_reason = "unread_same_urgent_in_monitor"
            elif (not u_same) or u_elapsed >= URGENT_COOLDOWN_S:
                u_body = "0-Token 巡检守护发现高优运维/换窗断档告警（独立快通道，15m冷却）：\n" + "\n".join(
                    f"- {ln}" for ln in urgent_lines
                )
                try:
                    ar_mail.send(
                        "monitor", "monitor",
                        f"[0-Token紧急运维告警] {len(urgent_lines)} 项待立即处置",
                        u_body[:1500],
                        push=False, qdir=QUEUE_DIR,
                    )
                    notified = True
                    st["last_urgent_hash"] = u_sig
                    st["last_urgent_keys"] = [list(k) for k in u_keys]
                    st["last_urgent_at"] = now
                    st["alerts_sent"] = int(st.get("alerts_sent", 0)) + 1
                except Exception:
                    pass
            else:
                suppressed_reason = "urgent_cooldown_active"
        else:
            st["last_urgent_hash"] = ""
            st["last_urgent_keys"] = []

        if normal_lines:
            sig, sig_keys = _alert_signature(normal_lines)
            prev_sig = str(st.get("last_alert_hash") or "")
            elapsed = now - float(st.get("last_alert_at", 0.0))
            same_sig = (sig == prev_sig)
            if same_sig and _has_unread_daemon_alert(QUEUE_DIR, "[0-Token守护告警]"):
                if not notified:
                    suppressed_reason = "unread_same_signature_in_monitor"
            elif (not same_sig) or elapsed >= COOLDOWN_S:
                body = "0-Token 巡检守护发现以下需人工/监控窗介入的告警（其余全绿）：\n" + "\n".join(
                    f"- {ln}" for ln in normal_lines
                )
                try:
                    ar_mail.send(
                        "monitor", "monitor",
                        f"[0-Token守护告警] {len(normal_lines)} 项待处理",
                        body[:1500],
                        push=False, qdir=QUEUE_DIR,
                    )
                    notified = True
                    st["last_alert_hash"] = sig
                    st["last_alert_keys"] = [list(k) for k in sig_keys]
                    st["last_alert_at"] = now
                    st["alerts_sent"] = int(st.get("alerts_sent", 0)) + 1
                except Exception:
                    pass
            elif not notified:
                suppressed_reason = "cooldown_active"
        else:
            st["last_alert_hash"] = ""
            st["last_alert_keys"] = []
    else:
        # Full recovery clears both hashes so any recurrence triggers immediately.
        st["last_alert_hash"] = ""
        st["last_alert_keys"] = []
        st["last_urgent_hash"] = ""
        st["last_urgent_keys"] = []

    _atomic_json(STATE_FILE, st)
    _atomic_json(HEARTBEAT, {
        "at": now,
        "at_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": os.getpid(),
        "status": "ok" if is_ok else "alerts",
        "rc": rc,
        "alert_count": len(alert_lines),
        "alerts": alert_lines[:6],
        "notified": notified,
        "suppressed_reason": suppressed_reason,
        "runs": st["runs"],
    })
    print(f"AUTO_MONITOR status={'OK' if is_ok else 'ALERTS'} alerts={len(alert_lines)} notified={notified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_once())
