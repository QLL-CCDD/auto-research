#!/usr/bin/env python3
"""GPT 委托宿主（P0-07 / P0-08 / P0-09 加固版）：把 Antigravity 发给 `gpt` 的委托变成一次受控 `codex exec`，零 token 等单。

关键保证：
- P0-07：配置 (`gpt_bridge_config.json`)、心跳 (`gpt_bridge_heartbeat.json`)、状态 (`gpt_bridge_state.json`) 彻底分离。
  配置永不被心跳覆盖；损坏或无法判定开关时停派并告警；识别旧版 `gpt_bridge.json` 时不凭空恢复自定义配置。
- P0-08：四类委托 (`cross_check` / `analyze` / `validate` / `branch_run`) 执行结构化权限合同校验：
  保留路径中的 `#` 定位；校验发件身份、题号、请求键、证据摘要、路径防逃逸/跨题、预算与累计分支总额、截止时间；
  只读类 (`cross_check` / `analyze`) 强制 `--sandbox read-only` 且由宿主代写回执；未授权场景零实派直接回 BLOCKED。
- P0-09：GPT 只交产物，宿主唯一发信并 ack；按业务请求键 + 不可变证据摘要去重（同键不同内容拒收）；
  每次执行隔离 `attempts/<attempt_id>/` 防吃旧 reply.json；超时/失联先查原队列与预约，已在跑或未知则挂起对账不重派；
  未知成本显式标 `null / unknown`；迟到 fatal 抄送审查与监控重新裁决。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as _dt
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ar_mail  # noqa: E402

_ENV_Q = os.environ.get("AUTO_RESEARCH_QUEUE_DIR", "").strip()
QUEUE_DIR = Path(_ENV_Q).resolve() if _ENV_Q else (
    Path(r"C:\Users\33539\Desktop\auto\offline-queue") if Path(r"C:\Users\33539\Desktop\auto\offline-queue").is_dir() else HERE)
REPO = HERE.parents[1] if (HERE.parents[1] / "scripts" / "research_batch.py").is_file() else HERE.parent / "auto-research"

CONFIG_FILE = "gpt_bridge_config.json"
HEARTBEAT_FILE = "gpt_bridge_heartbeat.json"
LEGACY_FILE = "gpt_bridge.json"
STATE = "gpt_bridge_state.json"
THREADS_FILE = "gpt_bridge_threads.json"
LOGS = "gpt_bridge_logs"

VERDICTS = ("OK", "ISSUES", "BLOCKED", "DONE")
KINDS = ("cross_check", "validate", "branch_run", "analyze")
READONLY_KINDS = ("cross_check", "analyze")
GENERAL_CONTROLLER_DIR = Path("scripts", "controller_v14")
GENERAL_RUNTIME_DIR = Path("_scratch", "codex_a2r_physics_20261218", "controller_v14")
GENERAL_EXECUTION_ROUTE = "astra_high_v1"
GENERAL_MOTHER_PLAN = "astra_mother_v1"
CLI_START_TRANSIENT = -30
GENERAL_EXECUTION_PROFILES = {
    "code_edit": "astra_high_coding",
    "debug": "astra_high_coding",
    "script_repro": "astra_high_coding",
    "run_only": "astra_high_run_only",
}
DEFAULTS = {
    "enabled": True,
    "codex": "",
    "model": "gpt-6.3-astra",
    "effort": "high",
    "effort_by_kind": {
        "analyze": "high",
        "cross_check": "high",
        "validate": "high",
        "branch_run": "high",
    },
    "model_by_profile": {
        "astra_high_analysis": "gpt-6.3-astra",
        "astra_high_judgment": "gpt-6.3-astra",
        "astra_high_coding": "gpt-6.3-astra",
        "astra_high_run_only": "gpt-6.3-astra",
        "sol_high_coding": "gpt-6.2-sol",
        "sol_high_run_only": "gpt-6.2-sol",
    },
    "effort_by_profile": {
        "astra_high_analysis": "high",
        "astra_high_judgment": "high",
        "astra_high_coding": "high",
        "astra_high_run_only": "high",
        "sol_high_coding": "high",
        "sol_high_run_only": "high",
    },
    "workdir": str(REPO.parent),
    "repo": str(REPO),
    "timeout_s": 6 * 3600,
    "max_parallel": 2,
    "windows_write_parallel": 1,
    "windows_write_stagger_s": 45,
    "stall_warn_s": 120,
    "stall_timeout_s": 1200,
    "exit_grace_s": 45,
    "max_attempts": 2,
    "topic_branch_budget_cap_gpuh": 999.0,
    "stage0a_analyze_cap_per_topic": 1,
    "context_pack_max_bytes": 16000,
    "require_evidence_files_exist": True,
    "thread_reuse_enabled": True,
    "thread_reuse_ttl_s": 600,
    "thread_reuse_max_tokens": 120000,
    "thread_reuse_max_turns": 4,
    "local_readonly_retry_delay_s": 10,
}

_JUDGMENT_HINTS = (
    "科学判断", "独立判断", "反例", "替代解释", "新颖性", "成文价值", "归因", "机制",
    "机理", "假说", "证伪", "盲审", "审稿", "可辨识", "novelty", "counterexample",
    "falsif", "scientific", "hypothesis", "attribution", "publishable", "judgment",
)
_CODING_HINTS = (
    "写码", "改码", "编程", "调试", "修复脚本", "补脚本", "复算脚本", "实现脚本",
    "重构", "修bug", "patch", "refactor", "debug", "implement", "script", "code_edit",
    "coding", "fix bug",
)
_RUN_ONLY_HINTS = (
    "只运行", "仅运行", "原样复现", "重跑", "run_only", "replay only", "re-run only",
)


_NEGATION_CLAUSE_RE = re.compile(
    r"(?:不做|不涉及|无需|不要|不含|免做|不进行|禁止|勿做|不负责|no\s+|without\s+|skip\s+|do\s+not\s+)"
    r"[^，。；;\n,.!！?？]{0,24}",
    flags=re.IGNORECASE,
)
_THESIS_BG_RE = re.compile(r"\[\[THESIS_BG\]\].*?\[\[/THESIS_BG\]\]", flags=re.S)


def _strip_background_blocks(text: str) -> str:
    """Remove frozen thesis background blocks so research-story wording does not misroute task classification."""
    return _THESIS_BG_RE.sub(" ", str(text or ""))


def _strip_negated_clauses(text: str) -> str:
    """Remove negated clauses like '不做科学判断' / 'without scientific judgment' before hint matching."""
    return _NEGATION_CLAUSE_RE.sub(" ", _strip_background_blocks(text))


def _general_execution_profile_matches(route: dict, task_mode: str) -> bool:
    expected = GENERAL_EXECUTION_PROFILES.get(str(task_mode))
    return (
        expected is not None
        and isinstance(route, dict)
        and not route.get("blocked_hybrid")
        and (route.get("profile"), route.get("model"), route.get("effort"))
        == (expected, "gpt-6.3-astra", "high")
    )


def resolve_model_and_effort(
    kind: str,
    meta: dict,
    body: str,
    cfg: dict,
    contract: dict,
) -> dict:
    """Shared model/effort routing for both dry-run and real codex exec argv.

    Policy (2026-12-22):
    - Inspects ONLY pure request body (never metadata/paths containing 'script' etc.).
    - Strips negated clauses so '只实现复算脚本，不做科学判断' routes cleanly to gpt-6.2-sol high.
    - analyze / cross_check / independent scientific judgment -> gpt-6.3-astra high.
    - execution on a validated general request marked astra_high_v1 -> gpt-6.3-astra high.
    - other explicit coding / debugging / repro script (without judgment) -> gpt-6.2-sol high.
    - Genuine mixed/hybrid tasks (coding + scientific judgment) are flagged `blocked_hybrid=True` so
      pre-execution gates reject them and require splitting responsibilities before launch.
    """
    k = str(kind or "").strip().lower()
    model_map = dict(DEFAULTS["model_by_profile"])
    if isinstance(cfg.get("model_by_profile"), dict):
        model_map.update(cfg["model_by_profile"])
    eff_prof_map = dict(DEFAULTS["effort_by_profile"])
    if isinstance(cfg.get("effort_by_profile"), dict):
        eff_prof_map.update(cfg["effort_by_profile"])
    eff_kind_map = cfg.get("effort_by_kind") if isinstance(cfg.get("effort_by_kind"), dict) else {}

    warnings: list[str] = []
    blocked_hybrid = False
    explicit_mode = str(
        meta.get("task_mode") or meta.get("execution_profile") or meta.get("work_type") or ""
    ).strip().lower()
    # Use ONLY pure body (not metadata/paths), and strip negated clauses before keyword matching
    body_positive = _strip_negated_clauses(str(body or "")).lower()

    if k in ("analyze", "cross_check"):
        profile = "astra_high_analysis"
        reason = f"kind={k} requires independent analysis/judgment (Astra 6.3 High)"
        if explicit_mode in ("code_edit", "coding", "debug", "script_repro", "run_only"):
            warnings.append(f"kind={k} ignores coding mode '{explicit_mode}' and stays on Astra 6.3 High")
    elif k in ("validate", "branch_run"):
        has_judgment = any(h in body_positive for h in _JUDGMENT_HINTS)
        has_coding = any(h in body_positive for h in _CODING_HINTS)
        has_run_only = any(h in body_positive for h in _RUN_ONLY_HINTS)

        if explicit_mode in ("science_judgment", "judgment", "analysis", "scientific"):
            if has_coding:
                profile = "astra_high_judgment"
                blocked_hybrid = True
                reason = "explicit science_judgment mixed with coding instructions -> split required"
                warnings.append("HYBRID_SPLIT_REQUIRED: 科学判断与接令写码混合，须拆分为 Astra 6.3 High(判断) 与 Sol 6.2 High(写码) 两单")
            else:
                profile = "astra_high_judgment"
                reason = f"explicit task_mode={explicit_mode} -> Astra 6.3 High"
        elif explicit_mode in ("hybrid", "mixed"):
            profile = "astra_high_judgment"
            blocked_hybrid = True
            reason = "explicit hybrid task -> rejected before execution; split responsibilities required"
            warnings.append("HYBRID_SPLIT_REQUIRED: 混合任务(判断+写码)执行前退回，须拆分为独立判断(Astra 6.3 High)与接令写码(Sol 6.2 High)两单")
        elif explicit_mode in ("code_edit", "coding", "debug", "script_repro"):
            if has_judgment:
                profile = "astra_high_judgment"
                blocked_hybrid = True
                reason = f"task_mode={explicit_mode} conflicts with positive scientific-judgment request in body -> split required"
                warnings.append("HYBRID_SPLIT_REQUIRED: 写码单正文含正向科学判断/反例要求，执行前退回拆分职责")
            else:
                profile = "sol_high_coding"
                reason = f"explicit instructed coding/script task_mode={explicit_mode} -> Sol 6.2 High"
        elif explicit_mode == "run_only":
            if has_judgment:
                profile = "astra_high_judgment"
                blocked_hybrid = True
                reason = "task_mode=run_only conflicts with positive scientific-judgment request in body -> split required"
                warnings.append("HYBRID_SPLIT_REQUIRED: run_only 正文含正向科学判断要求，执行前退回拆分职责")
            else:
                profile = "sol_high_run_only"
                reason = "explicit run_only reproduction -> Sol 6.2 High"
        else:
            if has_judgment and has_coding:
                profile = "astra_high_judgment"
                blocked_hybrid = True
                reason = "inferred hybrid (judgment + coding) -> rejected before execution; split required"
                warnings.append("HYBRID_SPLIT_REQUIRED: 检测到判断+写码混合职责，执行前退回，须拆单并显式声明 task_mode")
            elif has_judgment:
                profile = "astra_high_judgment"
                reason = "inferred scientific judgment -> Astra 6.3 High"
            elif has_coding:
                profile = "sol_high_coding"
                reason = "inferred instructed coding/debug/script task -> Sol 6.2 High"
            elif has_run_only:
                profile = "sol_high_run_only"
                reason = "inferred run_only reproduction without scientific judgment -> Sol 6.2 High"
            else:
                profile = "astra_high_judgment"
                reason = "default conservative routing for unspecified validate/branch_run -> Astra 6.3 High"
                warnings.append("未声明 task_mode 且非纯编程/纯运行，保守分配 Astra 6.3 High（建议在 front-matter 显式写 task_mode）")
    else:
        profile = "astra_high_analysis"
        reason = f"fallback for unknown kind={k} -> Astra 6.3 High"

    general_profile = GENERAL_EXECUTION_PROFILES.get(explicit_mode)
    if (contract.get("execution_route") == GENERAL_EXECUTION_ROUTE
            and general_profile and profile in {"sol_high_coding", "sol_high_run_only"}):
        profile = general_profile
        reason = f"general execution task_mode={explicit_mode} -> Astra 6.3 High"
        model = str(model_map[profile]).strip()
        effort = str(eff_prof_map[profile]).strip()
    else:
        model = str(model_map.get(profile) or cfg.get("model") or "gpt-6.3-astra").strip()
        effort = str(eff_prof_map.get(profile) or eff_kind_map.get(k) or cfg.get("effort") or "high").strip()

    return {
        "profile": profile,
        "model": model,
        "effort": effort,
        "reason": reason,
        "warnings": warnings,
        "blocked_hybrid": blocked_hybrid,
    }


def build_codex_argv(
    cfg: dict,
    contract: dict,
    route: dict,
    last_msg_path: Path,
    req_path: Path,
    attempt_dir: Path,
    resume_thread_id: str | None = None,
) -> list[str]:
    """Build exact codex exec argv using the shared route object.

    When resume_thread_id is supplied, emits `codex -a never exec [exec-opts] resume [resume-opts] <id> -`
    so sandbox/workdir/add-dir flags stay enforced while reusing short-TTL prompt cache.
    """
    if resume_thread_id:
        argv = [
            cfg["codex"], "-a", "never", "exec",
            "-C", cfg["workdir"],
            "--sandbox", contract["sandbox_mode"],
        ]
        if contract["sandbox_mode"] == "workspace-write":
            argv += [
                "-c", f"sandbox_workspace_write.network_access={'true' if contract['network_access'] else 'false'}",
                "--add-dir", str(QUEUE_DIR), "--add-dir", cfg["repo"], "--add-dir", str(attempt_dir),
            ]
        else:
            argv += ["--add-dir", cfg["repo"], "--add-dir", str(req_path.parent)]
        argv += [
            "resume",
            "-m", route["model"],
            "-c", f'model_reasoning_effort="{route["effort"]}"',
            "--skip-git-repo-check",
            "--output-last-message", str(last_msg_path),
            "--json",
            resume_thread_id,
            "-",
        ]
        return argv

    topic_dir = contract.get("local_topic_dir")
    receipt_only = contract.get("receipt_only_recovery")
    workdir = str(attempt_dir) if receipt_only else topic_dir or cfg["workdir"]
    argv = [
        cfg["codex"], "-a", "never", "exec", "-m", route["model"],
        "-c", f'model_reasoning_effort="{route["effort"]}"', "-C", workdir, "--skip-git-repo-check",
        "--sandbox", contract["sandbox_mode"], "--output-last-message", str(last_msg_path),
    ]
    if contract["sandbox_mode"] == "workspace-write":
        argv += ["-c", f"sandbox_workspace_write.network_access={'true' if contract['network_access'] else 'false'}"]
        if receipt_only:
            ok_iso, iso_resolved, iso_err = _safe_isolated_workdir(Path(cfg["repo"]), contract.get("isolated_workdir") or "")
            if not ok_iso or iso_resolved is None:
                raise ValueError(iso_err)
            roots = [str(iso_resolved)]
        elif topic_dir:
            ok_iso, iso_resolved, iso_err = _safe_isolated_workdir(
                Path(cfg["repo"]), contract.get("isolated_workdir") or "", require_nested=True
            )
            if not ok_iso or iso_resolved is None:
                raise ValueError(iso_err)
            isolated_parent = iso_resolved.parent
            roots = [str(QUEUE_DIR)] if contract["allow_gpu"] else []
            roots.append(str(isolated_parent))
        else:
            roots = [str(QUEUE_DIR), cfg["repo"], str(attempt_dir)]
        for root in dict.fromkeys(roots):
            argv += ["--add-dir", root]
    else:
        argv += ["--add-dir", cfg["repo"], "--add-dir", str(req_path.parent)]
    for key, value in contract.get("gpu_submission_identity", {}).items():
        argv += ["-c", f"shell_environment_policy.set.{key}={json.dumps(value)}"]
    argv += ["--json", "-"]
    return argv


def _thread_scope_key(contract: dict, route: dict) -> str | None:
    """Strict allowlist for short-TTL thread reuse: ONLY read-only `analyze` (never cross_check, confirm, or workspace-write)."""
    topic = str(contract.get("topic") or "").strip()
    if not topic:
        return None
    if str(contract.get("sandbox_mode") or "") != "read-only":
        return None
    if str(contract.get("kind") or "").strip().lower() != "analyze":
        return None
    if str(contract.get("stage") or "").strip().lower() == "confirm":
        return None
    if contract.get("fresh_thread") is True:
        return None
    profile = str(route.get("profile") or "")
    model = str(route.get("model") or "")
    effort = str(route.get("effort") or "")
    return f"{topic}|analyze|{profile}|{model}|{effort}|read-only"


def _pid_is_alive(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_threads() -> dict:
    p = QUEUE_DIR / THREADS_FILE
    if not p.is_file():
        return {"schema_version": 1, "scopes": {}}
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(d, dict) and isinstance(d.get("scopes"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"schema_version": 1, "scopes": {}}


def _mother_log_telemetry(path, attempt_id):
    """Read only the last invocation for this exact read-only Astra attempt."""
    if path.resolve() != path or not path.is_file():
        return {}
    marker = re.compile(
        rf"^=== [^\n]+ attempt \d+ \({re.escape(attempt_id)}\) "
        r"profile=astra_high_analysis model=gpt-6\.3-astra effort=high sandbox=read-only(?: |$)"
    )
    events = []
    thread_ids = set()
    matching = False
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("=== "):
                matching = bool(marker.match(line))
                events = []
                thread_ids = set()
            elif matching and line.startswith("{") and any(
                    key in line for key in ('"thread.started"', '"token_count"', '"turn.completed"')):
                try:
                    event = json.loads(line)
                except ValueError:
                    return {}
                events.append(line)
                if isinstance(event, dict) and event.get("type") == "thread.started":
                    thread_id = event.get("thread_id")
                    if not isinstance(thread_id, str):
                        return {}
                    thread_ids.add(thread_id)
    if len(thread_ids) != 1:
        return {}
    telemetry = _parse_codex_json_telemetry("".join(events).encode("utf-8"))
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", telemetry.get("thread_id") or ""):
        return {}
    return telemetry


def _accepted_batch_planning_receipt(area, records, batch):
    """Recover the frozen planning pointer from an older acceptance packet."""
    receipt = batch.get("receipt") or {}
    if not receipt.get("path") or not receipt.get("sha256"):
        return {}
    repo = area.parents[len(GENERAL_RUNTIME_DIR.parts) + 1]
    reply_path = repo / receipt["path"]
    rid = reply_path.parent.name
    rec = records.get(rid, {})
    packet_path = area / "bridge" / rid / "input.json"
    reply_expected = packet_path.with_name("reply.json")
    plan_path = area / "batches" / batch["event"] / "plan.json"
    prepare = batch["prepare"]
    if (rec.get("role") != "accept" or rec.get("topic") != area.name
            or reply_path != reply_expected or reply_path.resolve() != reply_path
            or plan_path.resolve() != plan_path or not plan_path.is_relative_to(area / "batches")
            or packet_path.resolve() != packet_path
            or rec["packet"]["path"] != packet_path.relative_to(repo).as_posix()):
        return {}
    try:
        raw = packet_path.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != rec["packet"]["sha256"]
                or hashlib.sha256(reply_path.read_bytes()).hexdigest() != receipt["sha256"]
                or hashlib.sha256(plan_path.read_bytes()).hexdigest() != prepare["plan_sha256"]):
            return {}
        packet = json.loads(raw)
        if (packet.get("role") != "accept" or packet.get("request_id") != rid
                or packet.get("event") != batch["event"]
                or packet.get("plan") != {"path": plan_path.relative_to(repo).as_posix(),
                                           "sha256": prepare["plan_sha256"]}):
            return {}
        return packet.get("planning_receipt", {})
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def _inherit_mother_thread(topic, area):
    """Adopt only an original, delivered planning attempt from this topic."""
    state_path = area / "state.json"
    if state_path.resolve() != state_path or not state_path.is_file():
        return {}
    state = _state()
    controller_state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    records = controller_state["requests"]
    batches = [controller_state.get("batch"), *controller_state.get("history", []),
               *(entry.get("batch") for entry in controller_state.get("reopened_batches", []))]
    plan_serial = re.compile(re.escape(topic) + r"-plan-(\d{4,})\Z")
    serial = re.compile(re.escape(topic) + r"-general-plan-(\d{4,})-[a-f0-9]{10}\Z")
    signed = {}
    for batch in batches:
        if batch and (match := plan_serial.fullmatch(batch.get("prepare", {}).get("plan_id", ""))):
            signed[int(match[1])] = batch
    terminal = controller_state.get("planning_terminal", {})
    if terminal and (match := serial.fullmatch(terminal.get("request", ""))):
        signed[int(match[1])] = {"planning_receipt": terminal.get("receipt")}
    if not signed:
        return {}
    latest = max(signed)
    batch = signed[latest]
    receipt = batch.get("planning_receipt") or _accepted_batch_planning_receipt(area, records, batch)
    receipt_path = receipt.get("path")
    if not receipt_path:
        return {}
    rid = Path(receipt_path).parent.name
    match = serial.fullmatch(rid)
    if not match or int(match[1]) != latest or rid not in records:
        return {}
    repo = area.parents[len(GENERAL_RUNTIME_DIR.parts) + 1]
    if repo / receipt_path != area / "bridge" / rid / "reply.json":
        return {}
    return _verified_mother_attempt(topic, area, rid, records[rid], state, reply_sha=receipt.get("sha256"))


def _verified_mother_attempt(topic, area, rid, rec, state, *, reply_sha=None, candidate=None):
    """Verify session provenance separately from any scientific signing decision."""
    if rec.get("topic") != topic or rec.get("role") != "plan" or not rec.get("local_handoff"):
        return {}
    mid = "local-" + rid
    row = state["by_request_key"].get(rid, {})
    job = state["jobs"].get(mid, {})
    attempt = job.get("attempt_id", "")
    contract = rec["contract"]
    route = contract.get("route", {})
    req = area / "bridge" / rid / "request.md"
    reply = req.with_name("reply.json")
    if reply_sha is None and candidate is None:
        return {}
    if (row.get("primary_mail") != mid or row.get("attempt_id") != attempt
            or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", attempt)
            or row.get("status") != "done" or row.get("topic") != topic
            or row.get("evidence_digest") != contract.get("evidence_digest")
            or job.get("request") != str(req) or job.get("contract") != contract
            or job.get("status") != "done" or job.get("rc") != 0 or job.get("local_receipt") is not True
            or job.get("verdict") not in {"OK", "DONE"} or job.get("local_handoff") != rec["local_handoff"]
            or not job.get("reply_sha256") or (reply_sha is not None and job["reply_sha256"] != reply_sha)
            or contract.get("sandbox_mode") != "read-only"
            or (route.get("profile"), route.get("model"), route.get("effort"))
            != ("astra_high_analysis", "gpt-6.3-astra", "high")
            or req.resolve() != req or reply.resolve() != reply):
        return {}
    try:
        if candidate is not None:
            repo = area.parents[len(GENERAL_RUNTIME_DIR.parts) + 1]
            input_path = req.with_name("input.json")
            attempt_dir = req.parent / "attempts" / attempt
            if (candidate.get("source_attempt") != attempt or rec.get("id") != rid
                    or contract.get("id") != rid or contract.get("topic") != topic
                    or rec.get("kind") != "analyze" or contract.get("kind") != "analyze"
                    or row.get("kind") != "analyze" or row.get("local_handoff") != rec["local_handoff"]
                    or job.get("sender") != "codex-local" or contract.get("planning_route") != GENERAL_MOTHER_PLAN
                    or contract.get("allow_write") is not False or contract.get("allow_gpu") is not False
                    or contract.get("budget_gpuh") != 0 or route.get("blocked_hybrid")
                    or rec.get("request") != req.relative_to(repo).as_posix()
                    or rec["packet"]["path"] != input_path.relative_to(repo).as_posix()
                    or any(path.resolve() != path for path in (input_path, attempt_dir / "reply.json",
                                                               attempt_dir / "last_message.txt"))):
                return {}
            raw_packet = input_path.read_bytes()
            packet = json.loads(raw_packet)
            if (hashlib.sha256(raw_packet).hexdigest()
                    != rec["packet"]["sha256"] or rec["packet"]["sha256"] != contract.get("planning_packet_sha256")
                    or (packet.get("role"), packet.get("request_id"), packet.get("planning_route"))
                    != ("plan", rid, GENERAL_MOTHER_PLAN)):
                return {}
        if (hashlib.sha256(req.read_bytes()).hexdigest() != rec["request_sha256"]
                or hashlib.sha256(reply.read_bytes()).hexdigest() != job.get("reply_sha256")):
            return {}
        result = _valid_attempt_reply(req.parent / "attempts" / attempt, contract, attempt)
        if not result or result["verdict"] != job["verdict"] or json.loads(reply.read_bytes()) != result:
            return {}
        payload = result.get("general")
        if (not isinstance(payload, dict) or payload.get("role") != "plan"
                or payload.get("packet_sha256") != rec["packet"]["sha256"]):
            return {}
        telemetry = _mother_log_telemetry(QUEUE_DIR / LOGS / (mid + ".log"), attempt)
        if candidate is not None and telemetry.get("thread_id") != candidate.get("thread_id"):
            return {}
        return {**telemetry, "last_request_id": rid, "source_attempt": attempt} if telemetry else {}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def _confirm_mother_candidate(topic, area, record):
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        return {}
    rid = candidate.get("last_request_id", "")
    thread = candidate.get("thread_id", "")
    if (not isinstance(rid, str) or not isinstance(thread, str)
            or not re.fullmatch(re.escape(topic) + r"-general-plan-\d{4,}-[a-f0-9]{10}", rid)
            or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", thread)
            or record.get("thread_id") not in (None, thread)):
        return {}
    state_path = area / "state.json"
    if state_path.resolve() != state_path or not state_path.is_file():
        return {}
    try:
        rec = json.loads(state_path.read_bytes())["requests"][rid]
        return _verified_mother_attempt(topic, area, rid, rec, _state(), candidate=candidate)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def _mother_lease_is_live(record):
    if not record.get("lease") or not _pid_is_alive(record.get("lease_pid")):
        return False
    previous = record.get("lease_pid_stamp")
    current = _process_stamp(record.get("lease_pid")) if previous is not None else None
    return previous is None or current is None or previous == current


def _rotate_mother(record, reason):
    if record.get("thread_id"):
        record.setdefault("history", []).append({
            key: record.get(key) for key in ("generation", "thread_id", "last_request_id", "source_attempt")
        } | {"reason": reason, "at": _now()})
        record["generation"] += 1
    for key in ("thread_id", "last_context_tokens", "model_context_window", "last_request_id", "source_attempt"):
        record.pop(key, None)
    record["reason"] = reason


def _adopt_mothers(topics, repo_root, *, dry_run):
    if any(not re.fullmatch(r"NV\d+-\d{2,}", topic) for topic in topics):
        raise ValueError("adopt-mothers requires explicit NV topic IDs")

    def adopt(data):
        mothers = data.setdefault("mothers", {})
        report = {}
        changed = False
        for topic in dict.fromkeys(topics):
            area = repo_root / GENERAL_RUNTIME_DIR / "general" / topic
            if topic in mothers:
                record = mothers[topic]
                result = record
                status = "existing" if record.get("thread_id") else "unavailable"
                if not record.get("thread_id") and not _mother_lease_is_live(record):
                    confirmed = _confirm_mother_candidate(topic, area, record)
                    if confirmed:
                        result = confirmed
                        status = "verified" if dry_run else "adopted"
                        record.update(confirmed, reason="verified_mother_session")
                        record.pop("candidate", None)
                        changed = True
            else:
                result = _inherit_mother_thread(topic, area) if (area / "state.json").is_file() else {}
                status = "verified" if dry_run else "adopted"
                if result:
                    mothers[topic] = {"generation": 1, "history": [], "reason": "inherited", **result}
                    changed = True
                else:
                    status = "unavailable"
            report[topic] = {"status": status, **{key: result.get(key) for key in
                                                ("thread_id", "last_request_id", "source_attempt")}}
        if changed and not dry_run:
            _atomic(QUEUE_DIR / THREADS_FILE, data)
        return report

    if dry_run:
        return adopt(_read_threads())
    with _lock("gpt_bridge_threads.lock", blocking=True, timeout=10.0) as got:
        if not got:
            raise RuntimeError("mother-window mapping lock is busy")
        return adopt(_read_threads())


def _acquire_mother_thread(topic, area, attempt_id):
    with _lock("gpt_bridge_threads.lock", blocking=True, timeout=10.0) as got:
        if not got:
            return None, None, "mother_lock_busy"
        data = _read_threads()
        mothers = data.setdefault("mothers", {})
        if topic not in mothers:
            inherited = _inherit_mother_thread(topic, area)
            mothers[topic] = {"generation": 1, "history": [], **inherited}
            mothers[topic]["reason"] = "inherited" if inherited else "first_plan"
        record = mothers[topic]
        if record.get("lease"):
            if _mother_lease_is_live(record):
                return None, None, "mother_in_use"
            record["stale_lease_reclaimed_at"] = _now()
        confirmed = _confirm_mother_candidate(topic, area, record)
        if confirmed:
            record.update(confirmed)
            record.pop("candidate", None)
        tokens = record.get("last_context_tokens")
        window = record.get("model_context_window")
        if isinstance(tokens, int) and isinstance(window, int) and window > 0 and tokens >= window:
            _rotate_mother(record, "context_capacity")
        lease = f"{attempt_id}:{os.getpid()}:{int(_now() * 1e6)}"
        record.update(lease=lease, lease_pid=os.getpid(), lease_pid_stamp=_process_stamp(os.getpid()))
        _atomic(QUEUE_DIR / THREADS_FILE, data)
        return record.get("thread_id"), lease, record["reason"]


def _release_mother_thread(topic, lease, rid, attempt, telemetry, ok, rotation):
    with _lock("gpt_bridge_threads.lock", blocking=True, timeout=10.0) as got:
        if not got:
            return
        data = _read_threads()
        record = data.get("mothers", {}).get(topic, {})
        if not lease or record.get("lease") != lease:
            return
        if rotation:
            _rotate_mother(record, rotation)
        thread = telemetry.get("thread_id")
        if ok and re.fullmatch(r"[A-Za-z0-9_-]{8,128}", thread or ""):
            record["candidate"] = {"thread_id": thread, "last_request_id": rid, "source_attempt": attempt}
        record.update(lease=None, lease_pid=None, lease_pid_stamp=None)
        _atomic(QUEUE_DIR / THREADS_FILE, data)


def _mother_resume_failure(raw):
    lines = raw.decode("utf-8", errors="replace").splitlines()
    errors = []
    for line in lines:
        if line.lower().startswith("error:"):
            errors.append(line)
        elif line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") in {"error", "turn.failed"}:
                errors.append(line)
    text = "\n".join(errors).lower()
    if re.search(r"context[_ ]length[_ ]exceeded|context window (?:is )?(?:full|exceeded)|maximum context length", text):
        return "context_limit"
    if re.search(r"(?:thread|session) (?:was )?not found|could not find (?:thread|session)|no rollout found", text):
        return "original_thread_unavailable"
    return None


def _acquire_reusable_thread(scope_key: str | None, cfg: dict, attempt_id: str) -> tuple[str | None, str | None, str, bool]:
    """Atomically claim a valid reusable thread_id with lease ownership; returns (thread_id, lease_id, reason, scope_busy)."""
    if not scope_key or not cfg.get("thread_reuse_enabled", True):
        return None, None, "disabled_or_unscoped", False
    ttl_s = max(0.0, float(cfg.get("thread_reuse_ttl_s", 600) or 0))
    max_tokens = int(cfg.get("thread_reuse_max_tokens", 120000) or 0)
    max_turns = int(cfg.get("thread_reuse_max_turns", 4) or 0)
    if ttl_s <= 0:
        return None, None, "ttl_zero", False
    stale_cap = max(float(cfg.get("timeout_s", 6 * 3600) or 21600) + 300.0, ttl_s)
    with _lock("gpt_bridge_threads.lock", blocking=True, timeout=10.0) as got:
        if not got:
            return None, None, "lock_busy", True
        data = _read_threads()
        rec = data["scopes"].get(scope_key)
        now = _now()
        lease_id = f"{attempt_id}:{os.getpid()}:{int(now * 1e6)}"
        if not isinstance(rec, dict) or not rec.get("thread_id"):
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, "miss", False
        if rec.get("in_use_by"):
            in_use_since = float(rec.get("in_use_since") or 0.0)
            holder_alive = _pid_is_alive(rec.get("lease_pid"))
            if holder_alive and (now - in_use_since) < stale_cap:
                return None, None, "in_use", True
            # Dead holder or exceeded timeout: reclaim scope cleanly as fresh
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, "reclaimed_stale_lease", False
        age = now - float(rec.get("last_used_at") or 0.0)
        if age < 0 or age > ttl_s:
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, f"expired({int(age)}s>{int(ttl_s)}s)", False
        last_tokens = rec.get("last_context_tokens")
        if last_tokens is None:
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, "telemetry_missing_rotate", False
        last_tokens = int(last_tokens)
        win_tokens = int(rec.get("model_context_window") or 0)
        est_next_delta = int(cfg.get("thread_reuse_est_next_delta", 35000) or 0)
        win_ratio = float(cfg.get("thread_reuse_window_ratio", 0.75) or 0.75)
        try:
            if str(HERE) not in sys.path:
                sys.path.insert(0, str(HERE))
            import context_watermarks as _cw_gb
            win_ratio = float(_cw_gb.load_policy(QUEUE_DIR).get("codex_reuse_window_ratio", win_ratio))
        except Exception:
            pass
        if win_tokens > 0 and (last_tokens + est_next_delta) >= int(win_tokens * win_ratio):
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, f"window_ratio_rotate({last_tokens}+{est_next_delta}>={int(win_tokens * win_ratio)})", False
        if max_tokens > 0 and last_tokens >= max_tokens:
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, f"tokens_full({last_tokens}>={max_tokens})", False
        turns = int(rec.get("turns") or 0)
        if max_turns > 0 and turns >= max_turns:
            data["scopes"][scope_key] = {
                "thread_id": None,
                "in_use_by": attempt_id,
                "lease_id": lease_id,
                "lease_pid": os.getpid(),
                "in_use_since": now,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
            return None, lease_id, f"turns_cap({turns}>={max_turns})", False
        rec["in_use_by"] = attempt_id
        rec["lease_id"] = lease_id
        rec["lease_pid"] = os.getpid()
        rec["in_use_since"] = now
        _atomic(QUEUE_DIR / THREADS_FILE, data)
        return str(rec["thread_id"]), lease_id, f"hit(age={int(age)}s,tok={last_tokens},turns={turns})", False


def _release_or_update_thread(
    scope_key: str | None,
    lease_id: str | None,
    *,
    thread_id: str | None = None,
    telemetry: dict | None = None,
    reused: bool = False,
    ok: bool = False,
    topic: str = "",
    rid: str = "",
) -> None:
    if not scope_key or not lease_id:
        return
    telem = telemetry or {}
    with _lock("gpt_bridge_threads.lock", blocking=True, timeout=10.0) as got:
        if not got:
            return
        data = _read_threads()
        prev = data["scopes"].get(scope_key)
        if not isinstance(prev, dict) or prev.get("lease_id") != lease_id:
            # Strict ownership check: never overwrite or delete another concurrent owner's thread
            return
        if ok and thread_id:
            prev_turns = int(prev.get("turns") or 0) if (reused and prev.get("thread_id") == thread_id) else 0
            data["scopes"][scope_key] = {
                "thread_id": thread_id,
                "topic": topic,
                "last_request_id": rid,
                "last_used_at": _now(),
                "last_context_tokens": telem.get("last_context_tokens"),
                "context_source": telem.get("context_source", "missing"),
                "model_context_window": telem.get("model_context_window"),
                "turn_input_tokens": int(telem.get("turn_input_tokens") or 0),
                "turn_output_tokens": int(telem.get("turn_output_tokens") or 0),
                "turn_cached_input_tokens": int(telem.get("turn_cached_input_tokens") or 0),
                "turns": prev_turns + 1,
                "in_use_by": None,
                "lease_id": None,
                "lease_pid": None,
                "in_use_since": None,
            }
            _atomic(QUEUE_DIR / THREADS_FILE, data)
        else:
            data["scopes"].pop(scope_key, None)
            _atomic(QUEUE_DIR / THREADS_FILE, data)


def _read_codex_session_last_context(thread_id: str | None) -> tuple[int | None, int | None]:
    """Read last-call context total_tokens and model_context_window from local Codex session JSONL."""
    if not thread_id or not re.fullmatch(r"[A-Za-z0-9\-_]{8,128}", thread_id):
        return None, None
    codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    sessions_dir = codex_home / "sessions"
    if not sessions_dir.is_dir():
        return None, None
    matches = sorted(sessions_dir.rglob(f"*{thread_id}*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        return None, None
    last_total = None
    ctx_window = None
    try:
        for line in matches[0].read_text(encoding="utf-8", errors="replace").splitlines():
            if '"token_count"' not in line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict) or ev.get("type") != "event_msg":
                continue
            payload = ev.get("payload")
            if not isinstance(payload, dict) or payload.get("type") != "token_count":
                continue
            info = payload.get("info")
            if not isinstance(info, dict):
                continue
            if isinstance(info.get("model_context_window"), int):
                ctx_window = info["model_context_window"]
            ltu = info.get("last_token_usage")
            if isinstance(ltu, dict) and isinstance(ltu.get("total_tokens"), int) and ltu["total_tokens"] > 0:
                last_total = ltu["total_tokens"]
    except OSError:
        return None, None
    return last_total, ctx_window


def _parse_codex_json_telemetry(raw_bytes: bytes, fallback_thread_id: str | None = None) -> dict:
    """Extract thread_id, turn cumulative tokens, and true last-call context tokens."""
    tid = fallback_thread_id
    turn_in = 0
    turn_out = 0
    turn_cached = 0
    explicit_last_ctx = None
    explicit_ctx_window = None
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "thread.started" and isinstance(ev.get("thread_id"), str) and ev["thread_id"].strip():
            tid = ev["thread_id"].strip()
        elif ev.get("type") == "event_msg" and isinstance(ev.get("payload"), dict):
            pl = ev["payload"]
            if pl.get("type") == "token_count" and isinstance(pl.get("info"), dict):
                info = pl["info"]
                if isinstance(info.get("model_context_window"), int):
                    explicit_ctx_window = info["model_context_window"]
                ltu = info.get("last_token_usage")
                if isinstance(ltu, dict) and isinstance(ltu.get("total_tokens"), int) and ltu["total_tokens"] > 0:
                    explicit_last_ctx = ltu["total_tokens"]
        elif ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            turn_in = int(u.get("input_tokens") or 0)
            turn_out = int(u.get("output_tokens") or 0)
            turn_cached = int(u.get("cached_input_tokens") or 0)
            if isinstance(u.get("last_context_tokens"), int) and u["last_context_tokens"] > 0:
                explicit_last_ctx = u["last_context_tokens"]

    last_ctx = explicit_last_ctx
    ctx_window = explicit_ctx_window
    source = "event_msg" if last_ctx is not None else "missing"
    if last_ctx is None and tid:
        sess_ctx, sess_win = _read_codex_session_last_context(tid)
        if sess_ctx is not None:
            last_ctx = sess_ctx
            source = "session_jsonl"
        if sess_win is not None:
            ctx_window = sess_win
    return {
        "thread_id": tid,
        "last_context_tokens": last_ctx,
        "context_source": source,
        "model_context_window": ctx_window,
        "turn_input_tokens": turn_in,
        "turn_output_tokens": turn_out,
        "turn_cached_input_tokens": turn_cached,
    }


def _now() -> float:
    return time.time()


def load_config_info() -> dict:
    """P0-07: read immutable config strictly separated from heartbeat.

    Returns {'ok': bool, 'status': 'ok'|'disabled'|'corrupt', 'config': dict, 'warning': str}.
    """
    cfg = dict(DEFAULTS)
    cfg_p = QUEUE_DIR / CONFIG_FILE
    leg_p = QUEUE_DIR / LEGACY_FILE
    warning = ""
    raw_obj = None

    if cfg_p.is_file():
        try:
            raw_obj = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            return {"ok": False, "status": "corrupt", "config": cfg,
                    "warning": f"{CONFIG_FILE} unreadable/corrupt: {exc}"}
        if not isinstance(raw_obj, dict):
            return {"ok": False, "status": "corrupt", "config": cfg,
                    "warning": f"{CONFIG_FILE} must be a JSON object"}
        if "enabled" in raw_obj and not isinstance(raw_obj["enabled"], bool):
            return {"ok": False, "status": "corrupt", "config": cfg,
                    "warning": f"{CONFIG_FILE} 'enabled' must be boolean"}
        cfg.update({k: v for k, v in raw_obj.items() if k in DEFAULTS})
    elif leg_p.is_file():
        try:
            raw_obj = json.loads(leg_p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            return {"ok": False, "status": "corrupt", "config": cfg,
                    "warning": f"legacy {LEGACY_FILE} unreadable/corrupt: {exc}"}
        if not isinstance(raw_obj, dict):
            return {"ok": False, "status": "corrupt", "config": cfg,
                    "warning": f"legacy {LEGACY_FILE} must be a JSON object"}
        cfg_keys = [k for k in raw_obj if k in DEFAULTS]
        if cfg_keys:
            if "enabled" in raw_obj and not isinstance(raw_obj["enabled"], bool):
                return {"ok": False, "status": "corrupt", "config": cfg,
                        "warning": f"legacy {LEGACY_FILE} 'enabled' must be boolean"}
            cfg.update({k: raw_obj[k] for k in cfg_keys})
            warning = f"using legacy {LEGACY_FILE}; migrate custom settings to {CONFIG_FILE}"
        else:
            # Legacy file only holds heartbeat fields -> do NOT hallucinate custom config
            warning = f"legacy {LEGACY_FILE} contains heartbeat only; using safe defaults"

    if not cfg.get("enabled", True):
        return {"ok": True, "status": "disabled", "config": cfg, "warning": warning}
    return {"ok": True, "status": "ok", "config": cfg, "warning": warning}


def config() -> dict:
    return load_config_info()["config"]


def _atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    p.parent.mkdir(parents=True, exist_ok=True)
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
        d = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}
    except (OSError, ValueError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    d.setdefault("jobs", {})
    d.setdefault("by_request_key", {})
    return d


def _mutate(fn):
    with _lock("gpt_bridge_state.lock") as got:
        if not got:
            raise SystemExit("GPTB_LOCK_TIMEOUT")
        st = _state()
        out = fn(st)
        _atomic(QUEUE_DIR / STATE, st)
        return out


_STD_BRIDGE_RK_RE_HOST = re.compile(r"^NV[1-9]\d*-\d{2,}-general-[a-z]+-\d{4,}-[0-9a-f]{10}$")


def _extract_expected_request_packet_sha(req_p: Path) -> tuple[str, str | None]:
    """Extract the unique bound execution/plan packet_sha256 from request markdown; fail-closed on missing/redirected/ambiguous files."""
    try:
        if not req_p.is_file() or req_p.resolve() != req_p:
            return "error", "request markdown missing or redirected"
        raw_txt = req_p.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return "error", "request markdown unreadable"
    digests = set(re.findall(r"\bpacket_sha256\s*=\s*([a-f0-9]{64})(?![a-f0-9])", _strip_background_blocks(raw_txt)))
    if len(digests) == 1:
        return "ok", next(iter(digests))
    if len(digests) == 0:
        return "absent", None
    return "error", "request markdown contains multiple distinct packet_sha256 digests"


_RFC_JSON_NUM_FULL_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_RFC_JSON_NUM_INCOMPLETE_RE = re.compile(
    r"^(?:-|(?:-?(?:0|[1-9]\d*)\.)|(?:-?(?:0|[1-9]\d*)(?:\.\d+)?[eE][+-]?))$"
)


def _load_json_object_strict(raw: bytes, label: str = "JSON") -> dict:
    """Decode UTF-8/UTF-8-SIG JSON object while strictly rejecting duplicate keys and non-standard NaN/Infinity constants."""
    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r} in {label}")
            out[k] = v
        return out

    def _no_const(tok):
        raise ValueError(f"non-standard JSON constant {tok!r} in {label}")

    try:
        obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_no_dups, parse_constant=_no_const)
    except ValueError as exc:
        raise ValueError(f"unreadable {label}: {exc}") from None
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    return obj


def _parse_genuine_eof_truncated_json(
    raw: bytes,
    *,
    forbid_positive_gpuh: bool = False,
    expected_identity: dict | None = None,
) -> dict | None:
    """Validate that raw is a genuine RFC 8259 EOF-truncated JSON object (completable solely by appending bytes)
    with zero duplicate keys, no non-standard constants, and verified completed identity/cost fields."""
    if not raw:
        return None
    raw_ws = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    if not raw_ws.lstrip(b" \t\r\n").startswith(b"{"):
        return None
    had_utf8_trunc = False
    utf8_tail_bytes = b""
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError as ude:
        # Allow ONLY a valid incomplete trailing multi-byte UTF-8 sequence cut off right at EOF (RFC 3629).
        if ude.end != len(raw):
            return None
        tail = raw[ude.start:]
        tlen = len(tail)
        if not (1 <= tlen <= 3):
            return None
        b0 = tail[0]
        if 0xC2 <= b0 <= 0xDF:
            need = 2
        elif 0xE0 <= b0 <= 0xEF:
            need = 3
        elif 0xF0 <= b0 <= 0xF4:
            need = 4
        else:
            return None
        if tlen >= need:
            return None
        for idx_b, b in enumerate(tail[1:], start=1):
            if not (0x80 <= b <= 0xBF):
                return None
            if idx_b == 1:
                if b0 == 0xE0 and b < 0xA0:
                    return None
                if b0 == 0xED and b > 0x9F:
                    return None
                if b0 == 0xF0 and b < 0x90:
                    return None
                if b0 == 0xF4 and b > 0x8F:
                    return None
        try:
            txt = raw[:ude.start].decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
        had_utf8_trunc = True
        utf8_tail_bytes = tail

    stripped = txt.lstrip(" \t\r\n")
    if not stripped.startswith("{"):
        return None
    # Reject complete JSON object (with or without trailing garbage).
    try:
        json.JSONDecoder().raw_decode(stripped)
        return None
    except json.JSONDecodeError:
        pass

    # Strict RFC 8259 prefix scanner -> minimal completion suffix -> full json.loads verification.
    n = len(stripped)
    i = 0
    stack: list[dict] = []  # {"kind": "obj"|"arr", "expect": ..., "cur_key": str|None}
    in_string = False
    ended_in_escape = False
    utf8_trunc_path: tuple[str, ...] | None = None
    completion_suffix = ""
    incomplete_paths: set[tuple[str, ...]] = set()
    padded_null_paths: set[tuple[str, ...]] = set()

    def _cur_path() -> tuple[str, ...]:
        out: list[str] = []
        for frame in stack:
            if frame["kind"] == "obj" and isinstance(frame.get("cur_key"), str):
                out.append(frame["cur_key"])
            else:
                return ()
        return tuple(out)

    while i < n:
        ch = stripped[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if not stack:
            if ch != "{":
                return None
            stack.append({"kind": "obj", "expect": "key_or_end", "cur_key": None})
            i += 1
            continue
        top = stack[-1]
        exp = top["expect"]
        if ch == "{":
            if exp not in ("val", "val_or_end"):
                return None
            top["expect"] = "comma_or_end"
            stack.append({"kind": "obj", "expect": "key_or_end", "cur_key": None})
            i += 1
            continue
        if ch == "[":
            if exp not in ("val", "val_or_end"):
                return None
            top["expect"] = "comma_or_end"
            stack.append({"kind": "arr", "expect": "val_or_end", "cur_key": None})
            i += 1
            continue
        if ch == "}":
            if top["kind"] != "obj" or exp not in ("key_or_end", "comma_or_end"):
                return None
            stack.pop()
            i += 1
            continue
        if ch == "]":
            if top["kind"] != "arr" or exp not in ("val_or_end", "comma_or_end"):
                return None
            stack.pop()
            i += 1
            continue
        if ch == ":":
            if top["kind"] != "obj" or exp != "colon":
                return None
            top["expect"] = "val"
            i += 1
            continue
        if ch == ",":
            if exp != "comma_or_end":
                return None
            if top["kind"] == "obj":
                top["expect"] = "key"
                top["cur_key"] = None
            else:
                top["expect"] = "val"
            i += 1
            continue
        if ch == '"':
            if exp not in ("key_or_end", "key", "val", "val_or_end"):
                return None
            is_key = exp in ("key_or_end", "key")
            j = i + 1
            esc = False
            u_rem = 0
            closed = False
            while j < n:
                cj = stripped[j]
                if ord(cj) < 0x20:
                    return None
                if u_rem > 0:
                    if cj not in "0123456789abcdefABCDEF":
                        return None
                    u_rem -= 1
                elif esc:
                    if cj == "u":
                        u_rem = 4
                    elif cj not in '"\\/bfnrt':
                        return None
                    esc = False
                elif cj == "\\":
                    esc = True
                elif cj == '"':
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                in_string = True
                if u_rem > 0 or esc:
                    ended_in_escape = True
                if u_rem > 0:
                    completion_suffix += ("0" * u_rem) + '"'
                elif esc:
                    completion_suffix += 'n"'
                else:
                    completion_suffix += '"'
                if is_key:
                    top["expect"] = "colon"
                    try:
                        k_done = json.loads(stripped[i:n] + completion_suffix)
                        if isinstance(k_done, str):
                            top["cur_key"] = k_done
                            p_now = _cur_path()
                            if p_now:
                                incomplete_paths.add(p_now)
                    except ValueError:
                        return None
                else:
                    p_now = _cur_path()
                    if p_now:
                        incomplete_paths.add(p_now)
                        if had_utf8_trunc:
                            utf8_trunc_path = p_now
                    top["expect"] = "comma_or_end"
                i = n
                break
            try:
                sval = json.loads(stripped[i:j])
            except ValueError:
                return None
            if is_key:
                top["cur_key"] = sval
                top["expect"] = "colon"
            else:
                top["expect"] = "comma_or_end"
            i = j
            continue
        # Primitive value (number / true / false / null)
        if exp not in ("val", "val_or_end"):
            return None
        j = i
        while j < n and stripped[j] not in " \t\r\n,}]":
            j += 1
        tok = stripped[i:j]
        at_eof = (j == n)
        if at_eof:
            if tok in ("true", "false", "null"):
                p_now = _cur_path()
                if p_now:
                    incomplete_paths.add(p_now)
                top["expect"] = "comma_or_end"
            elif any(lit.startswith(tok) for lit in ("true", "false", "null")):
                lit_match = next(lit for lit in ("true", "false", "null") if lit.startswith(tok))
                completion_suffix += lit_match[len(tok):]
                p_now = _cur_path()
                if p_now:
                    incomplete_paths.add(p_now)
                top["expect"] = "comma_or_end"
            elif _RFC_JSON_NUM_FULL_RE.fullmatch(tok):
                p_now = _cur_path()
                if p_now:
                    incomplete_paths.add(p_now)
                top["expect"] = "comma_or_end"
            elif _RFC_JSON_NUM_INCOMPLETE_RE.fullmatch(tok):
                completion_suffix += "0"
                p_now = _cur_path()
                if p_now:
                    incomplete_paths.add(p_now)
                top["expect"] = "comma_or_end"
            else:
                return None
            i = n
            break
        else:
            if tok not in ("true", "false", "null") and not _RFC_JSON_NUM_FULL_RE.fullmatch(tok):
                return None
            top["expect"] = "comma_or_end"
            i = j

    # Trailing multi-byte UTF-8 sequence is only legal inside an unterminated string outside \ / \u escapes!
    if had_utf8_trunc and (not in_string or ended_in_escape):
        return None
    if not stack:
        return None

    # Close remaining open frames minimally so strict json.loads validates the entire prefix & checks duplicate keys.
    while stack:
        frame = stack.pop()
        fk = frame["kind"]
        fe = frame["expect"]
        if fk == "obj":
            if fe == "key":
                completion_suffix += '"__eof_trunc_pad__":null}'
            elif fe == "colon":
                p_col = tuple(f["cur_key"] for f in (*stack, frame) if f["kind"] == "obj" and isinstance(f.get("cur_key"), str))
                if len(p_col) == len(stack) + 1:
                    incomplete_paths.add(p_col)
                    padded_null_paths.add(p_col)
                completion_suffix += ":null}"
            elif fe == "val":
                p_val = tuple(f["cur_key"] for f in (*stack, frame) if f["kind"] == "obj" and isinstance(f.get("cur_key"), str))
                if len(p_val) == len(stack) + 1:
                    incomplete_paths.add(p_val)
                    padded_null_paths.add(p_val)
                completion_suffix += "null}"
            elif fe in ("key_or_end", "comma_or_end"):
                completion_suffix += "}"
            else:
                return None
        else:
            if fe == "val":
                completion_suffix += "null]"
            elif fe in ("val_or_end", "comma_or_end"):
                completion_suffix += "]"
            else:
                return None

    completed = stripped + completion_suffix
    try:
        parsed = _load_json_object_strict(completed.encode("utf-8"), "truncated JSON")
    except ValueError:
        return None

    # Enforce completed identity fields AND reject impossible literals/types/UTF-8 prefixes even when cut at EOF.
    def _prefix_matches_expected(val_s: str, expected_opts: list[str], path_t: tuple[str, ...]) -> bool:
        if had_utf8_trunc and utf8_trunc_path == path_t:
            raw_pref = val_s.encode("utf-8") + utf8_tail_bytes
            return any(opt.encode("utf-8").startswith(raw_pref) for opt in expected_opts)
        return any(opt.startswith(val_s) for opt in expected_opts)

    if isinstance(expected_identity, dict):
        exp_id = expected_identity.get("id")
        if exp_id and "id" in parsed:
            val_id = parsed["id"]
            if ("id",) in incomplete_paths:
                if val_id is None:
                    if ("id",) not in padded_null_paths:
                        return None
                elif not isinstance(val_id, str) or not _prefix_matches_expected(val_id, [str(exp_id)], ("id",)):
                    return None
            elif val_id != exp_id:
                return None
        for k_id in ("attempt_id", "evidence_digest", "kind"):
            exp_v = expected_identity.get(k_id)
            if exp_v and k_id in parsed:
                val_k = parsed[k_id]
                if (k_id,) in incomplete_paths:
                    if val_k is not None and (not isinstance(val_k, str) or not _prefix_matches_expected(val_k, [str(exp_v)], (k_id,))):
                        return None
                elif val_k not in (None, "") and val_k != exp_v:
                    return None
        gen_chk = parsed.get("general")
        if "general" in parsed:
            if gen_chk is None:
                if ("general",) not in padded_null_paths:
                    return None
            elif not isinstance(gen_chk, dict):
                return None
        if isinstance(gen_chk, dict):
            if "role" in gen_chk:
                val_role = gen_chk["role"]
                if ("general", "role") in incomplete_paths:
                    if val_role is None:
                        if ("general", "role") not in padded_null_paths:
                            return None
                    elif not isinstance(val_role, str) or not _prefix_matches_expected(val_role, ["execution"], ("general", "role")):
                        return None
                elif val_role != "execution":
                    return None
            exp_pkt = expected_identity.get("packet_sha256")
            if exp_pkt and "packet_sha256" in gen_chk:
                val_pkt = gen_chk["packet_sha256"]
                if ("general", "packet_sha256") in incomplete_paths:
                    if val_pkt is not None and (
                        not isinstance(val_pkt, str)
                        or not _prefix_matches_expected(val_pkt, [str(exp_pkt)], ("general", "packet_sha256"))
                    ):
                        return None
                elif val_pkt not in (None, "") and val_pkt != exp_pkt:
                    return None
            allowed_out = expected_identity.get("allowed_outcomes")
            if allowed_out and "outcome" in gen_chk:
                val_out = gen_chk["outcome"]
                if ("general", "outcome") in incomplete_paths:
                    if val_out is None:
                        if ("general", "outcome") not in padded_null_paths:
                            return None
                    elif not isinstance(val_out, str) or not _prefix_matches_expected(val_out, [str(a) for a in allowed_out], ("general", "outcome")):
                        return None
                elif val_out not in allowed_out:
                    return None

    # Enforce cost safety on top-level gpuh and general.cpu_seconds.
    completed_gpuh: float | None = None
    completed_cpu: float | None = None
    if "gpuh" in parsed:
        if ("gpuh",) in incomplete_paths:
            return None
        gv = parsed["gpuh"]
        if gv is not None:
            if not _is_finite_number(gv) or float(gv) < 0.0:
                return None
            if float(gv) > 0.0:
                if forbid_positive_gpuh:
                    return None
                completed_gpuh = float(gv)
    gen_p = parsed.get("general")
    if isinstance(gen_p, dict) and "cpu_seconds" in gen_p:
        if ("general", "cpu_seconds") in incomplete_paths:
            return None
        cv = gen_p["cpu_seconds"]
        if cv is not None:
            if not _is_finite_number(cv) or float(cv) < 0.0:
                return None
            if float(cv) > 0.0:
                if forbid_positive_gpuh:
                    return None
                completed_cpu = float(cv)
    return {"completed_gpuh": completed_gpuh, "completed_cpu_seconds": completed_cpu}


def _is_genuine_eof_truncated_json(raw: bytes, *, forbid_positive_gpuh: bool = False, expected_identity: dict | None = None) -> bool:
    return _parse_genuine_eof_truncated_json(raw, forbid_positive_gpuh=forbid_positive_gpuh, expected_identity=expected_identity) is not None


def _verify_zero_cost_candidate(
    st: dict,
    rk: str,
    *,
    allow_unknown_without_reply: bool = False,
    repo_root: Path | None = None,
) -> tuple[dict | None, dict | None]:
    """Validate that a single request key can safely be zero-reconciled without wiping unknown/positive GPU cost."""
    row = (st.get("by_request_key") or {}).get(rk)
    if not isinstance(row, dict):
        return None, None
    mid = row.get("primary_mail")
    job = (st.get("jobs") or {}).get(mid) if mid else None
    if row.get("status") in {"running", "recovery_pending"} or (
            isinstance(job, dict) and job.get("status") in {"running", "recovery_pending"}):
        raise ValueError(f"refusing to zero-reconcile active Bridge request: {rk}")
    prev_actual = row.get("actual_gpuh")
    for actual in (prev_actual, (job or {}).get("actual_gpuh")):
        if actual is not None and (type(actual) not in (int, float) or actual != 0):
            raise ValueError(f"refusing to zero-reconcile request {rk} with non-zero or invalid actual_gpuh={actual!r}")
    req_raw = (job or {}).get("request") if isinstance(job, dict) else None
    stored_reply_sha = (job or {}).get("reply_sha256") if isinstance(job, dict) else None
    has_stored_sha = isinstance(stored_reply_sha, str) and bool(stored_reply_sha.strip())
    if has_stored_sha and not req_raw:
        raise ValueError(f"refusing to zero-reconcile request {rk}: reply_sha256 recorded but request path missing")
    verified_receipt = None
    blocked_null_gpuh_receipt = None
    contract = (job or {}).get("contract", {})
    att_id = row.get("attempt_id") or ((job or {}).get("attempt_id") if isinstance(job, dict) else None)
    if req_raw:
        req_p = Path(req_raw)
        candidates = [req_p.with_name("reply.json")]
        candidates.extend(sorted((req_p.parent / "attempts").glob("*/reply.json")))
        parent_raw_cache: bytes | None = None
        if has_stored_sha:
            parent_p_chk = candidates[0]
            if not parent_p_chk.is_file() or parent_p_chk.resolve() != parent_p_chk:
                raise ValueError(f"refusing to zero-reconcile request {rk}: promoted reply.json missing or redirected")
            try:
                parent_raw_cache = parent_p_chk.read_bytes()
            except OSError as exc:
                raise ValueError(f"refusing to zero-reconcile request {rk}: unreadable promoted reply ({exc})") from None
            if hashlib.sha256(parent_raw_cache).hexdigest() != stored_reply_sha.strip().lower():
                raise ValueError(f"refusing to zero-reconcile request {rk}: promoted reply.json missing or sha256 tampered")

        def _no_dup_pairs_z(pairs):
            out = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"duplicate JSON key {k!r}")
                out[k] = v
            return out

        pkt_status_z, expected_req_pkt_sha = _extract_expected_request_packet_sha(req_p)
        is_unpromoted_z = (not has_stored_sha) and (not candidates[0].is_file())
        is_unpromoted_rc_fail_z = is_unpromoted_z and isinstance(job, dict) and job.get("rc") not in (None, 0)
        for rep_p in candidates:
            if rep_p.is_file() or (rep_p == candidates[0] and parent_raw_cache is not None):
                if pkt_status_z == "error":
                    raise ValueError(
                        f"refusing to zero-reconcile request {rk}: {expected_req_pkt_sha}"
                    )
                parent_reply = rep_p == candidates[0]
                raw_rep_bytes = b""
                try:
                    if parent_reply and parent_raw_cache is not None:
                        raw_rep_bytes = parent_raw_cache
                    else:
                        if rep_p.resolve() != rep_p:
                            raise ValueError("redirected original reply")
                        raw_rep_bytes = rep_p.read_bytes()
                    rep = json.loads(raw_rep_bytes.decode("utf-8-sig"), object_pairs_hook=_no_dup_pairs_z)
                    if not isinstance(rep, dict):
                        raise ValueError("original reply is not an object")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if (is_unpromoted_rc_fail_z and not parent_reply and rep_p.parent.name == att_id
                            and _parse_genuine_eof_truncated_json(
                                raw_rep_bytes,
                                forbid_positive_gpuh=True,
                                expected_identity={
                                    "id": rk,
                                    "attempt_id": att_id,
                                    "evidence_digest": row.get("evidence_digest"),
                                    "kind": row.get("kind"),
                                    "packet_sha256": expected_req_pkt_sha if pkt_status_z == "ok" else None,
                                    "allowed_outcomes": {"infrastructure", "not_run"},
                                },
                            ) is not None):
                        continue
                    raise ValueError(f"refusing to zero-reconcile request {rk}: unreadable original reply (truncated JSON)") from None
                except (OSError, ValueError) as exc:
                    raise ValueError(f"refusing to zero-reconcile request {rk}: unreadable original reply ({exc})") from None
                gpuh = rep.get("gpuh")
                is_zero_gpuh = type(gpuh) in (int, float) and float(gpuh) == 0.0
                rep_verdict = rep.get("verdict")
                if is_unpromoted_z:
                    verdict_match = (
                        rep_verdict in {"OK", "DONE", "BLOCKED"}
                        and row.get("verdict") in (None, "BLOCKED", rep_verdict)
                        and isinstance(job, dict) and job.get("verdict") in (None, "BLOCKED", rep_verdict)
                    )
                else:
                    verdict_match = (
                        rep_verdict in {"OK", "DONE", "BLOCKED"}
                        and row.get("verdict") == rep_verdict
                        and isinstance(job, dict) and job.get("verdict") == rep_verdict
                    )
                is_blocked_null_gpuh = (
                    gpuh is None
                    and allow_unknown_without_reply
                    and verdict_match
                )
                if not is_zero_gpuh and not is_blocked_null_gpuh:
                    raise ValueError(f"refusing to zero-reconcile request {rk}: original reply has gpuh={gpuh!r}")
                gen = rep.get("general")
                fields = {"attempt_id": att_id, "evidence_digest": row.get("evidence_digest"), "kind": row.get("kind")}
                pkt_mismatch = (
                    isinstance(gen, dict)
                    and pkt_status_z == "ok"
                    and gen.get("packet_sha256") not in (None, "")
                    and gen.get("packet_sha256") != expected_req_pkt_sha
                )
                if (rep.get("id") != rk or not all(fields.values()) or contract.get("id") != rk
                        or contract.get("evidence_digest") != fields["evidence_digest"]
                        or (job or {}).get("attempt_id") != att_id
                        or (not parent_reply and rep_p.parent.name != att_id)
                        or any((parent_reply or rep.get(key) not in (None, "")) and rep.get(key) != expect for key, expect in fields.items())
                        or not isinstance(gen, dict) or gen.get("role") != "execution"
                        or gen.get("outcome") not in {"infrastructure", "not_run"}
                        or pkt_mismatch):
                    if is_blocked_null_gpuh:
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original reply has gpuh=None")
                    raise ValueError(f"refusing to zero-reconcile request {rk}: original reply identity or outcome is unverified")
                normalized = {**rep, **fields, **({"gpuh": None} if is_blocked_null_gpuh else {})}
                if is_zero_gpuh:
                    if blocked_null_gpuh_receipt is not None:
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original reply has gpuh=None")
                    if verified_receipt is not None and verified_receipt != normalized:
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original receipts conflict")
                    verified_receipt = normalized
                else:
                    if verified_receipt is not None:
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original reply has gpuh=None")
                    raw_cpu = gen.get("cpu_seconds")
                    if raw_cpu is not None and (not _is_finite_number(raw_cpu) or float(raw_cpu) < 0.0):
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original reply has invalid cpu_seconds={raw_cpu!r}")
                    if blocked_null_gpuh_receipt is not None and blocked_null_gpuh_receipt != normalized:
                        raise ValueError(f"refusing to zero-reconcile request {rk}: original receipts conflict")
                    blocked_null_gpuh_receipt = normalized
    # Always verify gpu_tasks.json even when a receipt claims gpuh=0 so no active/unverified
    # or non-zero GPU queue task can be silently reconciled to zero cost.
    store = QUEUE_DIR / "gpu_tasks.json"
    _cfg_repo: Path | None = REPO.resolve()
    _cfg_p = QUEUE_DIR / CONFIG_FILE
    if _cfg_p.is_file():
        try:
            _cfg_obj = json.loads(_cfg_p.read_text(encoding="utf-8-sig"))
            if not isinstance(_cfg_obj, dict):
                _cfg_repo = None
            elif "repo" in _cfg_obj:
                if isinstance(_cfg_obj["repo"], str) and _cfg_obj["repo"].strip():
                    _cfg_repo = Path(_cfg_obj["repo"].strip()).resolve()
                else:
                    _cfg_repo = None
        except Exception:
            _cfg_repo = None
    # If allow_gpu=True and no verified zero-cost receipt exists, a missing gpu_tasks.json cannot prove zero GPU cost.
    queue_clear = True if (verified_receipt is not None or contract.get("allow_gpu") is not True) else False
    has_queue_store = False
    strict_zero_tasks_ok = False
    verified_receipt_tasks_ok = False
    if store.is_file():
        try:
            tasks = _load_json_object_strict(store.read_bytes(), "gpu_tasks.json")["tasks"]
            if isinstance(tasks, list) and all(isinstance(task, dict) for task in tasks):
                has_queue_store = True
                _rk_word_pat = re.compile(r"(?<![\w-])" + re.escape(rk) + r"(?![\w-])")
                _std_bridge_rk_pat = re.compile(r"^NV[1-9]\d*-\d{2,}-general-[a-z]+-\d{4,}-[0-9a-f]{10}$")
                _known_bridge_rks = st.get("by_request_key") if isinstance(st.get("by_request_key"), dict) else {}

                def _matches_zero_cost_task(task_obj: dict) -> bool:
                    av_m = str(task_obj.get("argv_task") or "").strip()
                    cg_m = task_obj.get("codex_general")
                    cgr_m = str(cg_m.get("request") or "").strip() if isinstance(cg_m, dict) else ""
                    if av_m == rk or cgr_m == rk:
                        return True
                    if cgr_m:
                        return False
                    if av_m and (av_m in _known_bridge_rks or bool(_std_bridge_rk_pat.fullmatch(av_m))):
                        return False
                    return bool(_rk_word_pat.search(str(task_obj.get("note") or "")))

                matching_tasks = [
                    task for task in tasks
                    if _matches_zero_cost_task(task)
                ]
                queue_clear = not matching_tasks

                def _task_zero_output_and_clean_argv(task_obj: dict) -> bool:
                    if _cfg_repo is None:
                        return False
                    argv_t = task_obj.get("argv")
                    if not isinstance(argv_t, list) or not argv_t or not all(isinstance(tok, str) for tok in argv_t):
                        return False
                    opts = [part.split("=", 1)[0] for part in argv_t]
                    if any(opts.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
                        return False
                    lj_t = _resolve_task_local_json(argv_t, _cfg_repo)
                    if lj_t is None:
                        return False
                    pend_t = lj_t.with_name(lj_t.name + ".pending")
                    return (not os.path.lexists(lj_t)) and (not os.path.lexists(pend_t))

                def _task_has_no_execution_or_dispatch_evidence(task_obj: dict) -> bool:
                    hist_t = task_obj.get("history")
                    for k in ("node", "runner_pid", "started_at", "resume_attempt", "remote_job_id", "result_sha256"):
                        v = task_obj.get(k)
                        if v is not None and v != "":
                            return False
                    return (
                        not task_obj.get("attempt_records")
                        and isinstance(hist_t, list)
                        and all(isinstance(ev, dict) for ev in hist_t)
                        and not any(
                            ev.get("ev") in {"dispatch", "exit", "runner_lost", "retry"}
                            for ev in hist_t
                        )
                    )

                def _task_has_exact_request_binding(task_obj: dict) -> bool:
                    av_t = str(task_obj.get("argv_task") or "").strip()
                    cg_t = task_obj.get("codex_general")
                    if cg_t is not None and not isinstance(cg_t, dict):
                        return False
                    cg_r = str(cg_t.get("request") or "").strip() if isinstance(cg_t, dict) else ""
                    if cg_r and cg_r != rk:
                        return False
                    is_custom_slug_t = False
                    is_note_only_t = False
                    if av_t and av_t != rk:
                        note_t = str(task_obj.get("note") or "")
                        if (cg_r or av_t in _known_bridge_rks or bool(_std_bridge_rk_pat.fullmatch(av_t))
                                or not _rk_word_pat.search(note_t)
                                or _note_is_ambiguous_for_request(note_t, rk, _known_bridge_rks)):
                            return False
                        is_custom_slug_t = True
                    elif not av_t and not cg_r:
                        note_t = str(task_obj.get("note") or "")
                        if (not _rk_word_pat.search(note_t)
                                or _note_is_ambiguous_for_request(note_t, rk, _known_bridge_rks)):
                            return False
                        is_note_only_t = True
                    if isinstance(cg_t, dict):
                        cg_a = str(cg_t.get("attempt") or "").strip()
                        if cg_a and (not att_id or cg_a != att_id):
                            return False
                    expected_tok = av_t if is_custom_slug_t else rk
                    argv_c = task_obj.get("argv")
                    if isinstance(argv_c, list) and all(isinstance(tok, str) for tok in argv_c):
                        if sum(1 for p in argv_c if p.split("=", 1)[0] == "--task") > 1:
                            return False
                        for i_c, tok_c in enumerate(argv_c):
                            if tok_c == "--task":
                                if is_note_only_t or i_c + 1 >= len(argv_c) or argv_c[i_c + 1].strip() != expected_tok:
                                    return False
                            elif tok_c.startswith("--task="):
                                if is_note_only_t or tok_c.split("=", 1)[1].strip() != expected_tok:
                                    return False
                    return av_t == rk or cg_r == rk or is_custom_slug_t or is_note_only_t

                def _is_monitor_pre_remote_cancel(task: dict) -> bool:
                    return (
                        _task_has_exact_request_binding(task)
                        and task.get("status") == "cancelled"
                        and task.get("reconcile_needed") is not True
                        and task.get("confirmed_never_entered_remote") is True
                        and _is_finite_number(task.get("actual_gpuh"))
                        and float(task.get("actual_gpuh")) == 0.0
                        and _task_has_no_execution_or_dispatch_evidence(task)
                        and _task_zero_output_and_clean_argv(task)
                        and any(
                            ev.get("ev") == "cancel" and ev.get("by") == "monitor"
                            for ev in task.get("history", [])
                        )
                    )

                def _is_never_dispatched_cancel(task: dict) -> bool:
                    return (
                        _task_has_exact_request_binding(task)
                        and task.get("status") == "cancelled"
                        and task.get("reconcile_needed") is not True
                        and type(task.get("attempts")) is int and task.get("attempts") == 0
                        and (
                            "actual_gpuh" not in task
                            or (_is_finite_number(task.get("actual_gpuh")) and float(task.get("actual_gpuh")) == 0.0)
                        )
                        and _task_has_no_execution_or_dispatch_evidence(task)
                        and _task_zero_output_and_clean_argv(task)
                        and any(
                            ev.get("ev") == "cancel" and ev.get("confirmed_stopped") is True
                            for ev in task.get("history", [])
                        )
                    )

                def _is_legacy_cancelled_zero_gpu(task: dict) -> bool:
                    if not _task_has_exact_request_binding(task):
                        return False
                    argv_l = task.get("argv")
                    return (
                        task.get("status") == "cancelled"
                        and task.get("reconcile_needed") is not True
                        and task.get("runner_pid") is None
                        and _is_finite_number(task.get("actual_gpuh"))
                        and float(task.get("actual_gpuh")) == 0.0
                        and _is_finite_number(task.get("est_gpuh"))
                        and float(task.get("est_gpuh")) == 0.0
                        and _is_finite_number(task.get("vram_mib"))
                        and float(task.get("vram_mib")) == 0.0
                        and (task.get("result_sha256") in (None, ""))
                        and (argv_l is None or _task_zero_output_and_clean_argv(task))
                        and isinstance(task.get("history", []), list)
                        and all(isinstance(ev, dict) for ev in (task.get("history") or []))
                        and not any(
                            ev.get("ev") in {"dispatch", "exit", "runner_lost", "retry"}
                            for ev in (task.get("history") or [])
                        )
                        and isinstance(task.get("attempt_records", []), list)
                        and all(
                            isinstance(r, dict)
                            and (
                                r.get("wall_s") is None
                                or (_is_finite_number(r.get("wall_s")) and float(r.get("wall_s")) == 0.0)
                            )
                            for r in (task.get("attempt_records") or [])
                        )
                    )

                def _is_monitor_verified_pre_staging_failed(task: dict) -> bool:
                    tid_t = str(task.get("id") or "").strip()
                    if not tid_t:
                        return False
                    if task.get("status") != "failed" or task.get("reconcile_needed") is True:
                        return False
                    if task.get("runner_pid") is not None or task.get("resume_attempt") not in (None, ""):
                        return False
                    if (task.get("remote_job_id") not in (None, "") or task.get("remote_attempt") not in (None, "")
                            or task.get("result_sha256") not in (None, "")):
                        return False
                    rc_val = task.get("rc")
                    if type(rc_val) is not int or rc_val == 0:
                        return False
                    if "actual_gpuh" not in task or not _is_finite_number(task.get("actual_gpuh")) or float(task.get("actual_gpuh")) != 0.0:
                        return False
                    # Strict exact request & Bridge attempt ownership (matches general_bridge.py 1:1)
                    if str(task.get("argv_task") or "").strip() != rk:
                        return False
                    cg = task.get("codex_general")
                    if not isinstance(cg, dict) or str(cg.get("request") or "").strip() != rk:
                        return False
                    cg_att = str(cg.get("attempt") or "").strip()
                    if not cg_att or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", cg_att):
                        return False
                    if not att_id or cg_att != att_id or (isinstance(job, dict) and job.get("attempt_id") != att_id):
                        return False
                    if not _task_zero_output_and_clean_argv(task):
                        return False
                    argv_t = task.get("argv") or []
                    if sum(1 for part in argv_t if part.split("=", 1)[0] == "--task") > 1:
                        return False
                    saw_task_flag = False
                    for idx_a, tok_a in enumerate(argv_t):
                        if tok_a == "--task":
                            if idx_a + 1 >= len(argv_t) or argv_t[idx_a + 1].strip() != rk:
                                return False
                            saw_task_flag = True
                        elif tok_a.startswith("--task="):
                            if tok_a.split("=", 1)[1].strip() != rk:
                                return False
                            saw_task_flag = True
                    if not saw_task_flag:
                        return False
                    recs = task.get("attempt_records")
                    att_n = task.get("attempts")
                    if (type(att_n) is not int or att_n < 1
                            or not isinstance(recs, list) or len(recs) != att_n
                            or not all(isinstance(r, dict) for r in recs)):
                        return False
                    if sorted(r.get("attempt") for r in recs if type(r.get("attempt")) is int) != list(range(1, att_n + 1)):
                        return False
                    for r in recs:
                        r_rc = r.get("rc")
                        if type(r_rc) is not int or r_rc == 0:
                            return False
                        if (r.get("remote_job_id") not in (None, "") or r.get("job") not in (None, "")
                                or r.get("resumed") is True):
                            return False
                        r_rem_att = r.get("remote_attempt")
                        if r_rem_att not in (None, "") and r_rem_att != f"{tid_t}-a{r.get('attempt')}":
                            return False
                        if r.get("cost_source") not in (None, "", "queue_wall_clock"):
                            return False
                        if "wall_s" in r and r.get("wall_s") is not None:
                            if not _is_finite_number(r.get("wall_s")) or float(r.get("wall_s")) < 0.0:
                                return False
                    hist_t = task.get("history")
                    if not isinstance(hist_t, list) or not hist_t or not all(isinstance(ev, dict) for ev in hist_t):
                        return False
                    last_exec_idx = -1
                    last_backfill_idx = -1
                    dispatch_count = 0
                    exit_count = 0
                    open_dispatches = 0
                    has_monitor_zero_backfill = False
                    pre_staging_source_re = re.compile(
                        r"^(?:(?:boden|colab|l40s|4090|5090|local)_)?(?:pre_staging|pre_remote|local_staging|staging_reject|never_entered_remote)[a-z0-9_]*_0_gpu$"
                    )
                    for idx, ev in enumerate(hist_t):
                        for forbidden_k in ("remote_job_id", "job", "remote_attempt", "resume_attempt"):
                            if ev.get(forbidden_k) not in (None, ""):
                                return False
                        ev_name = ev.get("ev")
                        if ev_name in {"runner_lost", "retry"}:
                            return False
                        if ev_name == "dispatch":
                            dispatch_count += 1
                            open_dispatches += 1
                            last_exec_idx = idx
                        elif ev_name == "exit":
                            if open_dispatches <= 0:
                                return False
                            open_dispatches -= 1
                            exit_count += 1
                            last_exec_idx = idx
                            if ev.get("remote_pending") is True:
                                return False
                            ev_rc = ev.get("rc")
                            if ev_rc is not None and (type(ev_rc) is not int or ev_rc == 0):
                                return False
                        elif ev_name == "backfill_actual_gpuh":
                            src = ev.get("source")
                            src_low = src.strip().lower() if isinstance(src, str) else ""
                            if (ev.get("by") != "monitor"
                                    or not _is_finite_number(ev.get("actual_gpuh"))
                                    or float(ev.get("actual_gpuh")) != 0.0
                                    or not src_low
                                    or "remote_executed" in src_low
                                    or not pre_staging_source_re.fullmatch(src_low)):
                                return False
                            has_monitor_zero_backfill = True
                            last_backfill_idx = idx
                    return (
                        dispatch_count == att_n
                        and exit_count == att_n
                        and open_dispatches == 0
                        and has_monitor_zero_backfill
                        and last_backfill_idx > last_exec_idx
                    )

                strict_zero_tasks_ok = bool(matching_tasks) and all(
                    _is_monitor_pre_remote_cancel(task)
                    or _is_never_dispatched_cancel(task)
                    or _is_monitor_verified_pre_staging_failed(task)
                    for task in matching_tasks
                )
                verified_receipt_tasks_ok = bool(matching_tasks) and all(
                    _is_monitor_pre_remote_cancel(task)
                    or _is_never_dispatched_cancel(task)
                    or _is_legacy_cancelled_zero_gpu(task)
                    or _is_monitor_verified_pre_staging_failed(task)
                    for task in matching_tasks
                )
            else:
                queue_clear = False
        except (OSError, ValueError, KeyError, TypeError):
            queue_clear = False
            has_queue_store = False
            strict_zero_tasks_ok = False
            verified_receipt_tasks_ok = False

    if verified_receipt is not None:
        if not (queue_clear or verified_receipt_tasks_ok):
            raise ValueError(f"refusing to zero-reconcile request {rk}: gpu_tasks.json still has unverified or non-zero GPU tasks")
    else:
        # A signed CPU-only local attempt is an explicit no-GPU authority. A manager's
        # broad recovery flag alone cannot convert a GPU-capable unknown cost to zero.
        binding = (job or {}).get("local_handoff")
        original_sender = (job or {}).get("sender")
        origin_ok = (original_sender == "codex-local" and row.get("local_handoff") == binding) if binding else (
            original_sender and original_sender == contract.get("from") and not row.get("local_handoff"))
        identity_ok = (
            (allow_unknown_without_reply or prev_actual == 0) and isinstance(job, dict) and origin_ok
            and row.get("attempt_id") == job.get("attempt_id") and contract.get("id") == rk
            and row.get("topic") == contract.get("topic")
            and row.get("evidence_digest") == contract.get("evidence_digest")
        )
        cpu_only = (
            identity_ok
            and contract.get("allow_gpu") is False and contract.get("network_access") is False
            and contract.get("budget_gpuh") == 0 and row.get("budget_gpuh", 0) == 0
            and queue_clear
        )
        verified_zero_gpu_tasks = identity_ok and strict_zero_tasks_ok
        monitor_unsubmitted_gpu = False
        unsub_err: str | None = None
        if (identity_ok
                and queue_clear
                and row.get("monitor_verified_unsubmitted_zero_gpu") is True
                and (job or {}).get("monitor_verified_unsubmitted_zero_gpu") is True
                and type(prev_actual) in (int, float) and float(prev_actual) == 0.0):
            if _cfg_repo is None:
                unsub_err = "bridge config repo invalid or unreadable"
            elif repo_root is not None and Path(repo_root).resolve() != _cfg_repo:
                unsub_err = "repo_root mismatches gpt_bridge_config.json repo"
            else:
                try:
                    _proof_r = row.get("unsubmitted_zero_gpu_proof")
                    _proof_j = (job or {}).get("unsubmitted_zero_gpu_proof")
                    if isinstance(_proof_r, dict) and _proof_j == _proof_r:
                        _mon_sess_r = str(_proof_r.get("monitor_session") or "").strip()
                        if not _mon_sess_r:
                            unsub_err = "proof missing monitor_session"
                        else:
                            _, _, _live_ev, _ = _verify_unsubmitted_zero_gpu_evidence(
                                st, rk, _cfg_repo, require_unmarked=False, monitor_cid=_mon_sess_r
                            )
                            if _proof_matches_live_evidence(_proof_r, _live_ev):
                                monitor_unsubmitted_gpu = True
                            else:
                                unsub_err = "unsubmitted_zero_gpu_proof fields mismatch live evidence"
                    else:
                        unsub_err = "missing or mismatched unsubmitted_zero_gpu_proof"
                except (OSError, ValueError, KeyError, TypeError) as _exc_u:
                    monitor_unsubmitted_gpu = False
                    unsub_err = str(_exc_u)
        err_suffix = f" ({unsub_err})" if unsub_err else ""
        if blocked_null_gpuh_receipt is not None:
            if not (cpu_only or (has_queue_store and (verified_zero_gpu_tasks or monitor_unsubmitted_gpu))):
                raise ValueError(
                    f"refusing to zero-reconcile request {rk}: original reply has gpuh=None "
                    f"and gpu_tasks.json lacks verified zero-cost proof{err_suffix}"
                )
        elif not (cpu_only or verified_zero_gpu_tasks or monitor_unsubmitted_gpu):
            raise ValueError(
                f"refusing to zero-reconcile request {rk} with unknown actual_gpuh and no zero-cost proof{err_suffix}"
            )
    return row, (job if isinstance(job, dict) else None)


def precheck_zero_cost_archived_requests(
    request_keys: list[str],
    *,
    allow_unknown_without_reply: bool = False,
    require_known_rks: list[str] | set[str] | None = None,
    repo_root: Path | None = None,
) -> None:
    """Read-only preflight verifying every key is eligible for zero-cost archival BEFORE committing state."""
    keys = [str(k).strip() for k in (request_keys or []) if str(k).strip()]
    if not keys:
        return
    req_known = {str(k).strip() for k in (require_known_rks or ()) if str(k).strip()}
    with _lock("gpu_tasks.lock", blocking=True) as got_qlock:
        if not got_qlock:
            raise RuntimeError("GPUQ_LOCK_TIMEOUT: could not acquire gpu_tasks.lock")
        with _lock("gpt_bridge_state.lock", blocking=True) as got_slock:
            if not got_slock:
                raise RuntimeError("GPTB_LOCK_TIMEOUT: could not acquire gpt_bridge_state.lock")
            st = _state()
            for rk in keys:
                row, job = _verify_zero_cost_candidate(
                    st, rk, allow_unknown_without_reply=allow_unknown_without_reply, repo_root=repo_root
                )
                if rk in req_known and (row is None or not isinstance(job, dict)):
                    raise ValueError(f"Bridge record missing for started request {rk}; cannot zero-reconcile")


def _verify_zero_cost_receipt_snapshot(receipt_snapshot: dict | None, repo_root: Path | None) -> None:
    """Re-verify booked zero-GPU receipt SHA-256 snapshot and attempts/ directory inside the Bridge state lock."""
    if not isinstance(receipt_snapshot, dict) or not receipt_snapshot:
        return
    if repo_root is None:
        raise ValueError("repo_root is required to verify archived zero-GPU receipt snapshot")
    root_res = Path(repo_root).resolve()
    for rid_s, files_s in receipt_snapshot.items():
        if not isinstance(files_s, dict):
            raise ValueError(f"malformed archived zero-GPU receipt snapshot for {rid_s}")
        att_dir_rel = files_s.get("__attempts_dir__")
        for rel_s, exp_sha_s in files_s.items():
            if rel_s == "__attempts_dir__":
                continue
            fp_s = root_res / Path(rel_s)
            if exp_sha_s is None:
                if os.path.lexists(fp_s):
                    raise ValueError(
                        f"archived zero-GPU receipt appeared between CPU booking and commit: {rel_s}"
                    )
            else:
                if not fp_s.is_file() or fp_s.resolve() != fp_s or not fp_s.resolve().is_relative_to(root_res):
                    raise ValueError(
                        f"archived zero-GPU receipt missing or redirected before commit: {rel_s}"
                    )
                if hashlib.sha256(fp_s.read_bytes()).hexdigest() != str(exp_sha_s).lower():
                    raise ValueError(
                        f"archived zero-GPU receipt changed between CPU booking and commit: {rel_s}"
                    )
        if isinstance(att_dir_rel, str) and att_dir_rel:
            att_dir_p = root_res / Path(att_dir_rel)
            if os.path.lexists(att_dir_p):
                if att_dir_p.resolve() != att_dir_p or not att_dir_p.resolve().is_relative_to(root_res):
                    raise ValueError(f"archived zero-GPU attempts dir redirected: {att_dir_rel}")
                if att_dir_p.is_dir():
                    for cur_rp in sorted(att_dir_p.glob("*/reply.json")):
                        cur_rel = cur_rp.relative_to(root_res).as_posix()
                        if cur_rel not in files_s:
                            raise ValueError(
                                f"unexpected archived zero-GPU attempt receipt appeared before commit: {cur_rel}"
                            )


def reconcile_zero_cost_archived_requests(
    request_keys: list[str],
    reason: str,
    *,
    allow_unknown_without_reply: bool = False,
    require_known_rks: list[str] | set[str] | None = None,
    receipt_snapshot: dict | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Atomically zero-reconcile archived zero-side-effect branch_run requests after strict per-request verification."""
    keys = [str(k).strip() for k in (request_keys or []) if str(k).strip()]
    if not keys:
        return []
    req_known = {str(k).strip() for k in (require_known_rks or ()) if str(k).strip()}

    def _apply(st: dict) -> list[str]:
        checked: list[tuple[str, dict, dict | None]] = []
        for rk in keys:
            row, job = _verify_zero_cost_candidate(
                st, rk, allow_unknown_without_reply=allow_unknown_without_reply, repo_root=repo_root
            )
            if rk in req_known and (row is None or not isinstance(job, dict)):
                raise ValueError(f"Bridge record missing for started request {rk}; cannot zero-reconcile")
            if row is not None:
                checked.append((rk, row, job))
        _verify_zero_cost_receipt_snapshot(receipt_snapshot, repo_root)
        updated: list[str] = []
        for rk, row, job in checked:
            row["status"] = "done"
            row["actual_gpuh"] = 0.0
            row["zero_side_effect_archived"] = True
            row["ended"] = row.get("ended") or _now()
            old_note = str(row.get("note") or "")
            if reason not in old_note:
                row["note"] = f"{reason} | {old_note}".strip(" |")
            if isinstance(job, dict):
                job["status"] = "done"
                job["actual_gpuh"] = 0.0
                job["zero_side_effect_archived"] = True
                job["ended"] = job.get("ended") or _now()
                jnote = str(job.get("note") or "")
                if reason not in jnote:
                    job["note"] = f"{reason} | {jnote}".strip(" |")
            updated.append(rk)
        return updated

    with _lock("gpu_tasks.lock", blocking=True) as got_qlock:
        if not got_qlock:
            raise RuntimeError("GPUQ_LOCK_TIMEOUT: could not acquire gpu_tasks.lock")
        return _mutate(_apply)


_UNSUBMITTED_ATTEMPT_HDR_RE = re.compile(
    r"^=== \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} attempt ([1-9]\d*) \((a[1-9]\d*_[0-9a-f]{8})\) "
    r"profile=\S+ model=\S+ effort=\S+ sandbox=\S+ thread_mode=(\S+) thread_id=\S+ reuse=\S+$"
)
_UNSUBMITTED_ALLOWED_JSON_EVENTS = frozenset({
    "thread.started", "turn.started", "error", "turn.failed",
    "item.started", "item.updated", "item.completed",
})
_UNSUBMITTED_ATTEMPT_DIR_RE = re.compile(r"^a[1-9]\d*_[0-9a-f]{8}$")
_UNSUBMITTED_REQ_DIR_ALLOWED_NAMES = frozenset({"request.md", "input.json", "attempts"})
_UNSUBMITTED_ATTEMPT_ALLOWED_FILES = frozenset({"context_pack.md", "last_message.txt", "progress.json"})
_UNSUBMITTED_FORBIDDEN_POSITIVE_RCS = frozenset({3221225786})  # Windows 0xC000013A STATUS_CONTROL_C_EXIT


def _proof_matches_live_evidence(proof: dict, live_ev: dict) -> bool:
    """Strictly verify all core fields (type + value) of an unsubmitted_zero_gpu_proof against live verified evidence."""
    if not isinstance(proof, dict) or not isinstance(live_ev, dict):
        return False
    mon_sess = proof.get("monitor_session")
    if not isinstance(mon_sess, str) or not mon_sess.strip():
        return False
    if not _is_finite_number(proof.get("verified_at")):
        return False
    return all(type(proof.get(k)) is type(v) and proof.get(k) == v for k, v in live_ev.items())


def _require_monitor_caller_host(action_label: str) -> str:
    """Enforce monitor-only authorization (AUTO_RESEARCH_MODE=explore + repo_manager_id.txt)."""
    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        raise ValueError(f"{action_label} requires AUTO_RESEARCH_MODE=explore")
    mon_file = QUEUE_DIR / "repo_manager_id.txt"
    if not mon_file.is_file() or mon_file.resolve() != mon_file:
        raise ValueError(f"{action_label} requires a deployed non-symlink repo_manager_id.txt")
    mon_cid = mon_file.read_text(encoding="utf-8-sig").strip()
    if not mon_cid:
        raise ValueError(f"{action_label} requires a non-empty repo_manager_id.txt")
    dir_env = (os.environ.get("AUTO_RESEARCH_DIRECTION_SESSION") or "").strip()
    ag_env = (os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
    present = [s for s in (dir_env, ag_env) if s]
    if not present:
        raise ValueError(f"{action_label} requires a bound monitor session ID")
    if dir_env and ag_env and dir_env != ag_env:
        raise ValueError(f"{action_label} received conflicting monitor session environment variables")
    if present[0] != mon_cid:
        raise ValueError(f"{action_label} is restricted to the deployed repo monitor session")
    return mon_cid


def _verify_unsubmitted_zero_gpu_log(
    log_p: Path, *, expected_attempts: int, expected_attempt_id: str
) -> tuple[str, dict]:
    """Fail-closed verification that Codex bridge log proves zero tool execution across ALL attempts; return (sha256, meta)."""
    logs_root = (QUEUE_DIR / LOGS).resolve()
    if not log_p.is_file() or log_p.resolve() != log_p or not log_p.resolve().is_relative_to(logs_root):
        raise ValueError(f"Bridge attempt log missing or redirected: {log_p}")
    raw = log_p.read_bytes()
    if not raw:
        raise ValueError(f"Bridge attempt log is empty: {log_p}")
    if not raw.endswith(b"\n"):
        raise ValueError(f"Bridge attempt log does not end with newline (possible truncated tail): {log_p}")
    if b"\x00" in raw:
        raise ValueError(f"Bridge attempt log contains NUL bytes: {log_p}")
    text_log = raw.decode("utf-8", errors="replace")
    lines = text_log.splitlines()

    # Exact host-formatted headers ONLY (no leading whitespace, no trailing payload injection)
    raw_headers: list[tuple[int, str, str, int]] = []
    for idx, line in enumerate(lines):
        m = _UNSUBMITTED_ATTEMPT_HDR_RE.match(line)
        if m:
            num_h, aid_h, mode_h = int(m.group(1)), m.group(2), m.group(3)
            if not aid_h.startswith(f"a{num_h}_"):
                raise ValueError(f"Bridge log header attempt number {num_h} mismatches attempt_id {aid_h!r} at line {idx + 1}")
            raw_headers.append((num_h, aid_h, mode_h, idx))
    if not raw_headers:
        raise ValueError(f"Bridge log attempt count mismatch (found=0, expected={expected_attempts})")

    # Any non-blank line before the first valid host header is rejected fail-closed
    for pre_idx in range(raw_headers[0][3]):
        if lines[pre_idx].strip():
            raise ValueError(f"Bridge log has unexpected non-blank content before first attempt header at line {pre_idx + 1}")

    def _no_dup_ev(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r} in Bridge log event")
            out[k] = v
        return out

    # Parse every raw segment strictly, then fold valid *_prelaunch_retry pairs (P2-3)
    logical_attempts: list[tuple[int, str]] = []
    seen_attempt_ids: set[str] = set()
    prev_seg_had_events = False
    saw_any_turn_started = False
    last_seg_launch_io_failed = False
    for seg_i, (num_h, aid_h, mode_h, start_idx) in enumerate(raw_headers):
        end_idx = raw_headers[seg_i + 1][3] if seg_i + 1 < len(raw_headers) else len(lines)
        is_prelaunch_continuation = (
            bool(logical_attempts)
            and logical_attempts[-1] == (num_h, aid_h)
            and mode_h.endswith("_prelaunch_retry")
            and not prev_seg_had_events
        )
        if not is_prelaunch_continuation:
            if aid_h in seen_attempt_ids:
                raise ValueError(f"Bridge log has duplicate attempt_id {aid_h!r} at line {start_idx + 1}")
            seen_attempt_ids.add(aid_h)
            logical_attempts.append((num_h, aid_h))

        open_turns = 0
        seg_had_events = False
        seg_launch_io_failed = False
        for idx in range(start_idx + 1, end_idx):
            line = lines[idx]
            if not line.strip():
                continue
            # Fail-closed on ANY line containing JSON braces (prevents stderr/stdout interleaving, ANSI/BOM prefix, or truncated JSON bypass)
            if "{" in line or "}" in line:
                if not (line.startswith("{") and line.endswith("}")):
                    raise ValueError(
                        f"Bridge log contains interleaved or malformed JSON fragment at line {idx + 1}; "
                        "cannot verify unsubmitted zero-GPU status"
                    )
                try:
                    ev = json.loads(line, object_pairs_hook=_no_dup_ev)
                except ValueError as exc:
                    raise ValueError(f"unparseable JSON event in Bridge log line {idx + 1}: {exc}") from None
                if not isinstance(ev, dict):
                    raise ValueError(f"non-object JSON event in Bridge log line {idx + 1}")
                seg_had_events = True
                ev_type = ev.get("type")
                if ev_type not in _UNSUBMITTED_ALLOWED_JSON_EVENTS:
                    raise ValueError(f"Bridge log contains non-zero-execution event type={ev_type!r} at line {idx + 1}")
                if ev_type == "turn.started":
                    open_turns += 1
                    saw_any_turn_started = True
                elif ev_type == "turn.failed":
                    if open_turns <= 0:
                        raise ValueError(f"Bridge log has unmatched turn.failed without turn.started at line {idx + 1}")
                    open_turns -= 1
                elif ev_type in {"item.started", "item.updated", "item.completed"}:
                    item = ev.get("item")
                    if not isinstance(item, dict) or item.get("type") != "error":
                        item_t = item.get("type") if isinstance(item, dict) else None
                        raise ValueError(
                            f"Bridge log contains tool/output item type={item_t!r} at line {idx + 1}; "
                            "cannot verify unsubmitted zero-GPU status"
                        )
            else:
                if line.lstrip().startswith("=== "):
                    raise ValueError(f"Bridge log contains malformed attempt header at line {idx + 1}")
                if line.startswith("codex launch or progress IO failed:"):
                    seg_launch_io_failed = True
        if open_turns != 0:
            raise ValueError(
                f"Bridge log attempt {num_h} ({aid_h}) ended with {open_turns} open turn(s) without terminal turn.failed; "
                "cannot verify unsubmitted zero-GPU status"
            )
        prev_seg_had_events = seg_had_events
        last_seg_launch_io_failed = seg_launch_io_failed

    if len(logical_attempts) != expected_attempts:
        raise ValueError(
            f"Bridge log attempt count mismatch (found={len(logical_attempts)}, expected={expected_attempts})"
        )
    if [n for n, _ in logical_attempts] != list(range(1, expected_attempts + 1)):
        raise ValueError("Bridge log attempt numbering is non-contiguous")
    if logical_attempts[-1][1] != expected_attempt_id:
        raise ValueError(
            f"Bridge log latest attempt_id {logical_attempts[-1][1]!r} does not match Bridge {expected_attempt_id!r}"
        )
    return hashlib.sha256(raw).hexdigest(), {
        "saw_turn_started": saw_any_turn_started,
        "last_launch_io_failed": last_seg_launch_io_failed,
    }


def _verify_unsubmitted_zero_gpu_evidence(
    st: dict,
    rk: str,
    repo_root: Path,
    *,
    require_unmarked: bool = True,
    monitor_cid: str | None = None,
) -> tuple[dict, dict, dict, bool]:
    """Objectively verify a reconcile_needed local_handoff branch_run never started execution or submitted any GPU work."""
    rk = str(rk or "").strip()
    if not rk:
        raise ValueError("request key is required")
    by_rk = st.get("by_request_key") if isinstance(st.get("by_request_key"), dict) else {}
    jobs = st.get("jobs") if isinstance(st.get("jobs"), dict) else {}
    row = by_rk.get(rk)
    if not isinstance(row, dict):
        raise ValueError(f"Bridge by_request_key missing {rk}")
    mid = row.get("primary_mail")
    job = jobs.get(mid) if isinstance(mid, str) and mid else None
    if not isinstance(job, dict):
        raise ValueError(f"Bridge jobs missing primary_mail {mid!r} for {rk}")

    is_idle_reconcile = (
        row.get("status") == "reconcile_needed"
        and job.get("status") == "reconcile_needed"
        and row.get("zero_side_effect_archived") is not True
        and job.get("zero_side_effect_archived") is not True
    )
    idempotent_archived = (
        (not require_unmarked)
        and row.get("status") == "done"
        and job.get("status") == "done"
        and row.get("zero_side_effect_archived") is True
        and job.get("zero_side_effect_archived") is True
    )
    if not (is_idle_reconcile or idempotent_archived):
        raise ValueError(
            f"request {rk} is not idle reconcile_needed (row={row.get('status')!r}, job={job.get('status')!r}, "
            f"zero_side_effect_archived={row.get('zero_side_effect_archived')!r})"
        )
    if job.get("pid") is not None or job.get("worker_pid") is not None:
        raise ValueError(f"request {rk} still has live pid/worker_pid")
    for forbidden_k in ("reconciled_harvest", "reconciled_science_harvest"):
        if row.get(forbidden_k) is not None or job.get(forbidden_k) is not None:
            raise ValueError(f"request {rk} already carries {forbidden_k}; cannot mark unsubmitted zero-GPU")

    contract = job.get("contract")
    if not isinstance(contract, dict):
        raise ValueError(f"request {rk} missing Bridge contract")
    topic = str(contract.get("topic") or "").strip()
    binding = job.get("local_handoff")
    if not isinstance(binding, str) or not binding.strip():
        raise ValueError(f"request {rk} lacks local_handoff binding; unsubmitted zero-GPU channel requires controller-managed local execution")
    original_sender = job.get("sender")
    origin_ok = (original_sender == "codex-local" and row.get("local_handoff") == binding and mid == f"local-{rk}")
    att_id = row.get("attempt_id")
    att_n = job.get("attempts")
    if (not origin_ok
            or contract.get("id") != rk
            or contract.get("kind") != "branch_run"
            or row.get("kind") != "branch_run"
            or not topic or row.get("topic") != topic
            or not contract.get("evidence_digest")
            or row.get("evidence_digest") != contract.get("evidence_digest")
            or not isinstance(att_id, str) or not re.fullmatch(r"a[1-9]\d*_[0-9a-f]{8}", att_id)
            or job.get("attempt_id") != att_id
            or type(att_n) is not int or att_n < 1
            or not att_id.startswith(f"a{att_n}_")):
        raise ValueError(f"request {rk} failed Bridge identity/attempt binding verification")

    rc = job.get("rc")
    rc_valid = (
        type(rc) is int
        and (
            (rc > 0 and rc not in _UNSUBMITTED_FORBIDDEN_POSITIVE_RCS)
            or rc == CLI_START_TRANSIENT
        )
    )
    if not rc_valid:
        raise ValueError(
            f"request {rk} requires positive non-abort exit code or CLI_START_TRANSIENT ({CLI_START_TRANSIENT}), got rc={rc!r}"
        )

    row_ag = row.get("actual_gpuh")
    job_ag = job.get("actual_gpuh")
    already_marked = (
        row.get("monitor_verified_unsubmitted_zero_gpu") is True
        and job.get("monitor_verified_unsubmitted_zero_gpu") is True
        and type(row_ag) in (int, float) and float(row_ag) == 0.0
        and type(job_ag) in (int, float) and float(job_ag) == 0.0
        and isinstance(row.get("unsubmitted_zero_gpu_proof"), dict)
        and job.get("unsubmitted_zero_gpu_proof") == row.get("unsubmitted_zero_gpu_proof")
    )
    if require_unmarked:
        if not already_marked:
            if row_ag is not None or job_ag is not None:
                raise ValueError(
                    f"request {rk} already has non-null actual_gpuh (row={row_ag!r}, job={job_ag!r})"
                )
            if (row.get("monitor_verified_unsubmitted_zero_gpu") is not None
                    or job.get("monitor_verified_unsubmitted_zero_gpu") is not None):
                raise ValueError(f"request {rk} has partial/inconsistent monitor_verified_unsubmitted_zero_gpu flag")
    else:
        if not already_marked:
            raise ValueError(f"request {rk} lacks consistent monitor_verified_unsubmitted_zero_gpu proof")

    # Isolated workdir check via canonical _safe_isolated_workdir + strict no-symlink parent equality
    repo_res = Path(repo_root).resolve()
    iso_rel = str(contract.get("isolated_workdir") or "").strip()
    iso_ok, iso_res, iso_err = _safe_isolated_workdir(repo_res, iso_rel, require_nested=True)
    if not iso_ok or iso_res is None:
        raise ValueError(f"request {rk} invalid isolated_workdir: {iso_err}")
    iso_path = repo_res / Path(iso_rel)
    if iso_res != iso_path:
        raise ValueError(f"request {rk} isolated_workdir parent is symlink-redirected: {iso_rel!r}")
    if os.path.lexists(iso_path):
        raise ValueError(
            f"request {rk} isolated_workdir already exists on disk ({iso_rel}); "
            "cannot verify unsubmitted zero-GPU status"
        )
    if os.path.lexists(iso_path.parent) and iso_path.parent.is_dir():
        if iso_path.parent.resolve() != iso_path.parent:
            raise ValueError(f"request {rk} isolated_workdir parent directory is redirected")
        for cand_p in iso_path.parent.iterdir():
            if cand_p.name.startswith(iso_path.name) and cand_p.name.endswith(".pending"):
                raise ValueError(f"request {rk} has stray pending reservation: {cand_p.name}")

    # Controller state verification (mandatory for all requests in this channel)
    state_p = repo_res / GENERAL_RUNTIME_DIR / "general" / topic / "state.json"
    if not state_p.is_file() or state_p.resolve() != state_p or not state_p.resolve().is_relative_to(repo_res):
        raise ValueError(f"controller state.json missing or redirected for topic {topic}: {state_p}")
    cstate = _load_json_object_strict(state_p.read_bytes(), f"{topic} state.json")
    if monitor_cid:
        pack_st = cstate.get("pack") if isinstance(cstate.get("pack"), dict) else {}
        handoff_tos = [
            h_e.get("to")
            for h_e in (cstate.get("handoffs") or [])
            if isinstance(h_e, dict) and h_e.get("to")
        ]
        role_id_vals: list[str] = []
        for role_fn in ("early_auditor_id.txt", "lead_controller_id.txt"):
            rf_p = QUEUE_DIR / role_fn
            if os.path.lexists(rf_p):
                if not rf_p.is_file() or rf_p.resolve() != rf_p:
                    raise ValueError(f"role binding file {role_fn} is redirected or unreadable")
                rv = rf_p.read_text(encoding="utf-8-sig").strip()
                if rv:
                    role_id_vals.append(rv)
        lanes_p = QUEUE_DIR / "nv_lanes.json"
        if os.path.lexists(lanes_p):
            if not lanes_p.is_file() or lanes_p.resolve() != lanes_p:
                raise ValueError("nv_lanes.json is redirected or unreadable")

            def _no_dup_lanes(pairs):
                out = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"duplicate JSON key {k!r} in nv_lanes.json")
                    out[k] = v
                return out

            try:
                lanes_raw = json.loads(lanes_p.read_text(encoding="utf-8-sig"), object_pairs_hook=_no_dup_lanes)
            except (OSError, ValueError) as exc:
                raise ValueError(f"nv_lanes.json is unreadable or malformed: {exc}") from None
            if isinstance(lanes_raw, list):
                lanes_list = lanes_raw
            elif isinstance(lanes_raw, dict) and isinstance(lanes_raw.get("lanes"), list):
                lanes_list = lanes_raw["lanes"]
            else:
                raise ValueError("nv_lanes.json has malformed lanes list")
            for ln in lanes_list:
                if isinstance(ln, dict) and ln.get("active", True) is True and ln.get("cid"):
                    role_id_vals.append(str(ln["cid"]).strip())
        forbidden_cids = {
            str(x).strip() for x in (
                pack_st.get("owner"), pack_st.get("direction_session"),
                cstate.get("executor"), cstate.get("hub"), *handoff_tos, *role_id_vals,
            ) if x
        }
        if monitor_cid in forbidden_cids:
            raise ValueError(f"monitor session {monitor_cid!r} conflicts with topic {topic} owner/direction/executor/hub/auditor/controller")
    srec = (cstate.get("requests") or {}).get(rk)
    if (not isinstance(srec, dict)
            or srec.get("local_handoff") != binding
            or srec.get("role") != "execution"
            or srec.get("evidence_digest") != contract.get("evidence_digest")
            or srec.get("contract") != contract):
        raise ValueError(f"controller state request record for {rk} does not match Bridge local_handoff/contract")
    for settled_k in ("harvest_reconcile", "science_harvest_collect", "interrupted_reconcile", "rejection", "replacement", "reopened_replaced"):
        if srec.get(settled_k) is not None:
            raise ValueError(f"controller state request record for {rk} already carries {settled_k}")

    # Zero reply / zero output / zero execution trace checks (bound to state.json request_sha256)
    if job.get("reply_sha256") not in (None, "") or job.get("local_receipt") is True:
        raise ValueError(f"request {rk} already recorded reply_sha256 or local_receipt")
    req_raw = job.get("request")
    srec_req_rel = srec.get("request")
    if not isinstance(req_raw, str) or not req_raw.strip() or not isinstance(srec_req_rel, str) or not srec_req_rel.strip():
        raise ValueError(f"request {rk} missing Bridge or controller request path")
    req_p = Path(req_raw)
    expected_req_p = (repo_res / Path(srec_req_rel))
    if (not req_p.is_file() or req_p.resolve() != req_p
            or not req_p.resolve().is_relative_to(repo_res)
            or expected_req_p.resolve() != req_p):
        raise ValueError(f"request {rk} request.md missing, redirected, or mismatched with state.json: {req_p}")
    if hashlib.sha256(req_p.read_bytes()).hexdigest() != srec.get("request_sha256"):
        raise ValueError(f"request {rk} request.md sha256 does not match controller state.json request_sha256")
    req_dir = req_p.parent
    for top_child in req_dir.iterdir():
        if top_child.name not in _UNSUBMITTED_REQ_DIR_ALLOWED_NAMES:
            raise ValueError(
                f"request {rk} request directory contains unexpected execution/reply artifact: {top_child.name}"
            )
        if top_child.is_symlink() or top_child.resolve() != top_child:
            raise ValueError(f"request {rk} request directory entry is symlink/junction: {top_child.name}")
    att_root = req_dir / "attempts"
    seen_progress_for_cur_attempt = False
    if os.path.lexists(att_root):
        if not att_root.is_dir() or att_root.resolve() != att_root or not att_root.resolve().is_relative_to(repo_res):
            raise ValueError(f"request {rk} attempts directory is redirected or not a directory")
        for att_entry in att_root.iterdir():
            if att_entry.is_symlink() or att_entry.resolve() != att_entry or not att_entry.resolve().is_relative_to(att_root):
                raise ValueError(f"request {rk} attempts entry is symlink/junction or escape: {att_entry.name}")
            if not att_entry.is_dir() or not _UNSUBMITTED_ATTEMPT_DIR_RE.fullmatch(att_entry.name):
                raise ValueError(
                    f"request {rk} attempts directory contains unexpected entry: {att_entry.name}"
                )
            for child in att_entry.iterdir():
                if child.is_symlink() or child.resolve() != child or not child.resolve().is_relative_to(att_entry):
                    raise ValueError(
                        f"request {rk} attempt {att_entry.name} contains symlink/junction: {child.name}"
                    )
                if not child.is_file() or child.name not in _UNSUBMITTED_ATTEMPT_ALLOWED_FILES:
                    raise ValueError(
                        f"request {rk} attempts subtree already contains unexpected execution artifact: "
                        f"{child.relative_to(req_dir).as_posix()}"
                    )
                if child.name == "last_message.txt":
                    if child.read_text(encoding="utf-8-sig", errors="replace").strip():
                        raise ValueError(
                            f"request {rk} produced non-empty last_message.txt: {child.relative_to(req_dir).as_posix()}"
                        )
                elif child.name == "progress.json":
                    prog_obj = _load_json_object_strict(child.read_bytes(), f"{rk} progress.json")
                    if prog_obj.get("phase") != "exited":
                        raise ValueError(f"request {rk} progress.json phase={prog_obj.get('phase')!r} != 'exited'")
                    pe = prog_obj.get("progress_events")
                    if pe is not None and (type(pe) is not int or pe < 0 or pe > 1):
                        raise ValueError(f"request {rk} progress.json progress_events={pe!r} exceeds zero-tool limit (<=1)")
                    if att_entry.name == att_id:
                        seen_progress_for_cur_attempt = True

    cbatch = cstate.get("batch")
    matched_slots: list[tuple[str, dict]] = []
    if isinstance(cbatch, dict):
        for iname, sl in (cbatch.get("items") or {}).items():
            if isinstance(sl, dict) and sl.get("request") == rk:
                matched_slots.append((str(iname), sl))
    if require_unmarked:
        if cstate.get("local_handoff") != binding:
            raise ValueError(f"controller state local_handoff does not match active handoff for {rk}")
        if len(matched_slots) != 1:
            raise ValueError(f"controller active batch must contain exactly 1 slot for {rk} (found={len(matched_slots)})")
        slot_item, slot_obj = matched_slots[0]
        completed_siblings = [
            str(iname) for iname, sl in (cbatch.get("items") or {}).items()
            if str(iname) != slot_item and isinstance(sl, dict) and sl.get("outcome") == "completed"
        ]
        if completed_siblings:
            raise ValueError(
                f"batch for {rk} already contains completed scientific sibling item(s) {sorted(completed_siblings)}; "
                "ops-recover cannot archive a batch with completed items"
            )
    else:
        if matched_slots:
            if idempotent_archived:
                raise ValueError(
                    f"request {rk} cannot accept zero_side_effect_archived status before controller batch archival"
                )
            if cstate.get("local_handoff") != binding or len(matched_slots) != 1:
                raise ValueError(f"controller active batch slot binding invalid for {rk}")
            slot_item, slot_obj = matched_slots[0]
        else:
            # Post-state-commit phase inside ops_recover/reopen_handoff: slot moved into reopened_batches
            reopen_by_idx: dict = {}
            for r in (cstate.get("local_reopens") or []):
                if not isinstance(r, dict):
                    continue
                r_idx = r.get("index")
                if r_idx is None:
                    continue
                if r_idx in reopen_by_idx:
                    raise ValueError(f"controller state local_reopens has duplicate index {r_idx!r}")
                reopen_by_idx[r_idx] = r
            arch_matches: list[tuple[str, dict]] = []
            for rb in (cstate.get("reopened_batches") or []):
                if not isinstance(rb, dict):
                    continue
                rb_b = rb.get("batch")
                if not isinstance(rb_b, dict):
                    continue
                lr_m = reopen_by_idx.get(rb.get("reopen_index"))
                if not isinstance(lr_m, dict) or lr_m.get("previous_handoff_sha256") != binding:
                    continue
                for iname, sl in (rb_b.get("items") or {}).items():
                    if isinstance(sl, dict) and sl.get("request") == rk:
                        arch_matches.append((str(iname), sl))
            if len(arch_matches) != 1:
                raise ValueError(
                    f"controller state lacks active or handoff-bound archived slot for {rk} (found={len(arch_matches)})"
                )
            slot_item, slot_obj = arch_matches[0]
    if (slot_obj.get("status") != "requested"
            or slot_obj.get("attempt") is not None
            or slot_obj.get("receipt") is not None
            or slot_obj.get("cost") is not None
            or slot_obj.get("outcome") is not None
            or slot_obj.get("artifacts") not in (None, [])
            or slot_obj.get("workdir") != iso_rel):
        raise ValueError(
            f"controller slot {slot_item!r} for {rk} is not an unclaimed requested slot "
            f"(status={slot_obj.get('status')!r}, attempt={slot_obj.get('attempt')!r})"
        )

    # Strict GPU queue check: gpu_tasks.json MUST exist, have 0 rows touching rk/att_id/mid/iso_rel,
    # 0 active/reconcile_needed same-topic rows (case-insensitive), and every terminal same-topic row
    # MUST bind a REAL prior execution rk (excluding other unsubmitted-zero-GPU rks) without duplicate --task flags!
    store = QUEUE_DIR / "gpu_tasks.json"
    if not store.is_file() or store.resolve() != store:
        raise ValueError(f"gpu_tasks.json missing or redirected; cannot prove zero GPU submission for {rk}")
    qobj = _load_json_object_strict(store.read_bytes(), "gpu_tasks.json")
    tasks = qobj.get("tasks")
    if not isinstance(tasks, list) or not all(isinstance(t, dict) for t in tasks):
        raise ValueError("gpu_tasks.json has malformed tasks list")

    topic_low = topic.lower()
    exp_dir_rel = str((cstate.get("pack") or {}).get("experiment_dir") or "").strip().replace("\\", "/").rstrip("/")
    known_topic_exec_rks: set[str] = {
        krk for krk, krow in by_rk.items()
        if (krk != rk
            and isinstance(krow, dict)
            and str(krow.get("topic") or "").strip().lower() == topic_low
            and krow.get("kind") == "branch_run"
            and krow.get("monitor_verified_unsubmitted_zero_gpu") is not True)
    }
    for krk, krec in (cstate.get("requests") or {}).items():
        if (krk != rk
                and isinstance(krec, dict)
                and krec.get("role") == "execution"
                and (by_rk.get(krk) or {}).get("monitor_verified_unsubmitted_zero_gpu") is not True):
            known_topic_exec_rks.add(krk)

    rk_word_pat = re.compile(r"(?<![\w-])" + re.escape(rk) + r"(?![\w-])")
    iso_path_pat = re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(iso_rel) + r"(?![A-Za-z0-9_.-])")
    exp_path_pat = (
        re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(exp_dir_rel) + r"(?![A-Za-z0-9_.-])")
        if exp_dir_rel not in {"", "."}
        else None
    )
    for t in tasks:
        tid_q = t.get("id")
        cg_t = t.get("codex_general")
        if cg_t is not None and not isinstance(cg_t, dict):
            raise ValueError(f"gpu_tasks.json task {tid_q!r} has malformed codex_general")
        raw_argv_t = t.get("argv")
        if raw_argv_t is not None and (not isinstance(raw_argv_t, list) or not all(isinstance(tok, str) for tok in raw_argv_t)):
            raise ValueError(f"gpu_tasks.json task {tid_q!r} has malformed argv")
        argv_t = raw_argv_t or []
        av_t = str(t.get("argv_task") or "").strip()
        cgr_t = str(cg_t.get("request") or "").strip() if isinstance(cg_t, dict) else ""
        cg_att_t = str(cg_t.get("attempt") or "").strip() if isinstance(cg_t, dict) else ""
        cg_mail_t = str(cg_t.get("mail") or "").strip() if isinstance(cg_t, dict) else ""
        note_t = str(t.get("note") or "")
        note_norm = note_t.replace("\\", "/")
        argv_norms = [tok.replace("\\", "/") for tok in argv_t]
        # Cross-topic direct hits on rk / attempt_id / primary_mail / isolated_workdir (path-boundary safe, POSIX & Windows slashes)
        if (av_t == rk or cgr_t == rk or cg_att_t == att_id or cg_mail_t == mid
                or rk_word_pat.search(note_t) or iso_path_pat.search(note_norm)
                or any(rk_word_pat.search(tok) or iso_path_pat.search(tok_n) for tok, tok_n in zip(argv_t, argv_norms))):
            raise ValueError(f"gpu_tasks.json already records task {tid_q!r} matching {rk}")
        cg_topic_t = str(cg_t.get("topic") or "").strip().lower() if isinstance(cg_t, dict) else ""
        hits_exp_dir = bool(exp_path_pat is not None) and (
            bool(exp_path_pat.search(note_norm))
            or any(bool(exp_path_pat.search(tok_n)) for tok_n in argv_norms)
        )
        if str(t.get("topic") or "").strip().lower() == topic_low or cg_topic_t == topic_low or hits_exp_dir:
            if t.get("status") not in {"done", "failed", "cancelled"} or t.get("reconcile_needed") is True:
                raise ValueError(
                    f"gpu_tasks.json has active or reconcile_needed task {tid_q!r} for topic {topic} "
                    f"(status={t.get('status')!r}, reconcile_needed={t.get('reconcile_needed')!r})"
                )
            task_flag_count = sum(1 for tok in argv_t if tok == "--task" or tok.startswith("--task="))
            if task_flag_count > 1:
                raise ValueError(f"gpu_tasks.json task {tid_q!r} has duplicate --task flag")
            opt_task = _opt_from_argv(argv_t, "--task").strip()
            if cgr_t and av_t and cgr_t != av_t:
                raise ValueError(f"gpu_tasks.json task {tid_q!r} has conflicting argv_task/codex_general.request")
            cand_other = cgr_t or av_t
            if opt_task and cand_other and opt_task != cand_other:
                raise ValueError(f"gpu_tasks.json task {tid_q!r} has conflicting --task flag vs {cand_other!r}")
            if not cand_other or cand_other not in known_topic_exec_rks:
                raise ValueError(
                    f"gpu_tasks.json has unattributed task {tid_q!r} for topic {topic}; "
                    f"cannot verify {rk} submitted zero GPU work"
                )

    # Codex CLI bridge log zero-tool-execution check + mandatory progress.json proof against orphaned codex child (R1-M2)
    log_p = QUEUE_DIR / LOGS / f"{mid}.log"
    log_sha, log_meta = _verify_unsubmitted_zero_gpu_log(log_p, expected_attempts=att_n, expected_attempt_id=att_id)
    is_prelaunch_no_child = (
        rc == CLI_START_TRANSIENT
        or (rc == 127 and log_meta["last_launch_io_failed"] and not log_meta["saw_turn_started"])
    )
    if not seen_progress_for_cur_attempt and not is_prelaunch_no_child:
        raise ValueError(
            f"request {rk} missing terminal attempts/{att_id}/progress.json; cannot rule out orphaned codex child"
        )

    evidence_summary = {
        "schema_version": 1,
        "request": rk,
        "primary_mail": mid,
        "topic": topic,
        "attempt_id": att_id,
        "attempts": att_n,
        "rc": rc,
        "slot_item": slot_item,
        "slot_status": "requested",
        "workdir": iso_rel,
        "workdir_absent": True,
        "gpu_tasks_checked": True,
        "log_rel": f"{LOGS}/{mid}.log",
        "log_sha256": log_sha,
        "verified_by": "monitor",
    }
    return row, job, evidence_summary, already_marked


def verify_unsubmitted_zero_gpu_request(
    rk: str,
    repo_root: Path,
    *,
    apply: bool = False,
    note: str = "",
) -> dict:
    """Monitor-only audited channel marking a never-started, zero-GPU-submission reconcile_needed execution."""
    rk = str(rk or "").strip()
    if not rk:
        raise ValueError("request key is required")
    mon_cid = None
    if apply:
        mon_cid = _require_monitor_caller_host("verify-unsubmitted-zero-gpu --apply")
    else:
        try:
            mon_cid = _require_monitor_caller_host("verify-unsubmitted-zero-gpu --dry-run")
        except ValueError:
            mon_cid = None

    with _lock("gpu_tasks.lock", blocking=True) as got_qlock:
        if not got_qlock:
            raise RuntimeError("GPUQ_LOCK_TIMEOUT: could not acquire gpu_tasks.lock")
        if not apply:
            with _lock("gpt_bridge_state.lock", blocking=True) as got_slock:
                if not got_slock:
                    raise RuntimeError("GPTB_LOCK_TIMEOUT: could not acquire gpt_bridge_state.lock")
                st_pre = _state()
                _, _, ev_pre, already_pre = _verify_unsubmitted_zero_gpu_evidence(
                    st_pre, rk, repo_root, require_unmarked=True, monitor_cid=mon_cid
                )
            return {
                "applied": False,
                "already_verified": already_pre,
                "monitor_authorized": bool(mon_cid),
                "proof": ev_pre,
            }

        def _apply_mark(st: dict) -> tuple[dict, bool]:
            row, job, ev_live, already_m = _verify_unsubmitted_zero_gpu_evidence(
                st, rk, repo_root, require_unmarked=True, monitor_cid=mon_cid
            )
            if already_m:
                existing_p = row.get("unsubmitted_zero_gpu_proof") or {}
                if not _proof_matches_live_evidence(existing_p, ev_live):
                    raise ValueError(
                        f"existing unsubmitted_zero_gpu_proof for {rk} conflicts with live evidence"
                    )
                return existing_p, True
            proof = dict(ev_live, monitor_session=mon_cid, note=str(note or "").strip(), verified_at=_now())
            tag = f"monitor-verified-unsubmitted-zero-gpu attempt={ev_live['attempt_id']}"
            if note.strip():
                tag = f"{tag}: {note.strip()}"
            row["monitor_verified_unsubmitted_zero_gpu"] = True
            row["actual_gpuh"] = 0.0
            row["unsubmitted_zero_gpu_proof"] = proof
            old_rn = str(row.get("note") or "")
            if tag not in old_rn:
                row["note"] = f"{tag} | {old_rn}".strip(" |")
            job["monitor_verified_unsubmitted_zero_gpu"] = True
            job["actual_gpuh"] = 0.0
            job["unsubmitted_zero_gpu_proof"] = proof
            old_jn = str(job.get("note") or "")
            if tag not in old_jn:
                job["note"] = f"{tag} | {old_jn}".strip(" |")
            return proof, False

        proof_out, already_out = _mutate(_apply_mark)
        return {
            "applied": not already_out,
            "already_verified": already_out,
            "monitor_authorized": True,
            "proof": proof_out,
        }


HARVEST_INFRA_STATUSES = {"infrastructure", "not_run", "failed", "stop_frozen"}
HARVEST_SCIENCE_STATUSES = frozenset({
    "completed", "ok", "done", "diagnostic_stop", "early_stop", "stopped",
    "budget_stop", "timeout_stop", "time_stop", "wall_stop",
})
HARVEST_NON_SCIENCE_STATUSES = frozenset({
    "infrastructure", "not_run", "failed", "stop_frozen",
    "error", "crash", "crashed", "aborted", "abort",
    "cancelled", "canceled", "pending", "queued", "running", "allocating",
    "unknown", "invalid", "incomplete", "cost_stop", "oom", "killed", "timeout",
})
HARVEST_NON_SCIENCE_STATUS_TOKENS = frozenset({
    "fail", "failed", "failure", "error", "err", "crash", "crashed", "abort", "aborted",
    "cancel", "canceled", "cancelled", "infra", "infrastructure", "oom", "kill", "killed",
    "pending", "running", "queued", "invalid", "incomplete", "broken", "denied",
    "reject", "rejected", "corrupt", "corrupted",
})
HARVEST_SCIENCE_GATE_RE = re.compile(r"^stop_gate[0-9a-z_]+$")
HARVEST_CUSTOM_SCIENCE_STATUS_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
HARVEST_INFRA_EARLY_STAGES = frozenset({
    "imports", "bootstrap", "preflight", "setup",
    "storage_stop", "storage_preflight", "disk_stop", "disk_preflight", "env_stop",
})
HARVEST_SCIENCE_PAYLOAD_KEYS = frozenset({
    "results", "metrics", "summary", "scores", "arms", "tasks", "eval", "evaluation", "episodes", "trajectories",
    "probe_receipt", "gate0", "gate0_passed", "duel_passed", "ours_sr", "ablation_sr", "baseline_srs",
    "duel_alt", "baselines", "ablation", "ablations", "accuracy", "success_rate",
    "scientific_episodes", "records", "gates",
})
HARVEST_SUBSTANTIVE_SCIENCE_EXTRA_KEYS = frozenset({"runs", "curve", "final", "scientific_episodes", "records", "gates"})
HARVEST_PARTIAL_SCIENCE_KEYS = frozenset({"partial_trials", "curve", "final", "runs", "forecasts"})
HARVEST_SCIENCE_FAILURE_KEYS = frozenset({"error", "exception", "traceback", "fatal_error", "child_error"})
HARVEST_RC_FAILURE_KEYS = frozenset({"child_rc", "returncode", "exit_code"})
HARVEST_DATASET_META_CONTAINERS = frozenset({
    "data", "dataset", "datasets", "inputs", "input", "dataset_info", "data_info",
})
HARVEST_DATASET_LIST_FORBID_CONTAINERS = frozenset({"data", "dataset", "datasets"})
HARVEST_DATASET_META_SIBLINGS = frozenset({
    "file", "path", "sha256", "dataset", "windows", "samples", "n_samples", "split", "source",
    "actions", "pixels", "qpos", "qvel", "terminals",
})
HARVEST_SCALAR_COUNT_META_KEYS = frozenset({"episodes", "trajectories"})
HARVEST_STORAGE_TOP_KEYS = frozenset({
    "selected", "inherited", "before_imports", "targets", "mounts", "paths",
    "ok", "error", "reason", "free", "free_bytes", "total", "total_bytes",
    "needed", "needed_bytes", "used", "used_bytes",
})
HARVEST_STORAGE_LEAF_KEYS = frozenset({
    "access", "dev", "existing", "free", "free_bytes", "mount", "path", "total", "total_bytes",
    "used", "used_bytes", "needed", "needed_bytes", "available", "writable", "ok", "error", "reason",
    "phase", "remaining", "staging", "final_each", "largest_observed", "logs_cache_cleanup",
})
HARVEST_EARLY_FORBIDDEN_NESTED_KEYS = frozenset({
    "seed", "seeds", "sr", "loss", "eval_loss", "train_loss", "val_loss",
    "reward", "rewards", "return", "returns", "score", "acc", "mse", "rmse", "mae",
    "data", "dataset", "datasets", "trial", "trials", "episode", "episodes",
    "trajectory", "trajectories", "step", "steps", "epoch", "epochs", "iter", "iters",
    "metric", "result", "pred", "predictions", "logits",
}) | HARVEST_SUBSTANTIVE_SCIENCE_EXTRA_KEYS
HARVEST_EARLY_FORBIDDEN_SUFFIXES = ("_loss", "_acc", "_sr", "_score", "_metric")
HARVEST_WALL_KEYS = ("wall_seconds", "wall_s", "elapsed")
HARVEST_CPU_KEYS = ("cpu_seconds", "cpu_s")
HARVEST_EARLY_ERROR_ENVELOPE_KEYS = frozenset({
    "request", "attempt", "stage", "status", "error", "failed_at", "reason", "traceback",
    "wall_s", "wall_seconds", "elapsed", "cpu_s", "cpu_seconds", "pid", "pgid", "host", "node", "device",
    "gpu", "gpu_id", "disk", "storage", "environment", "versions", "torch", "fp32", "affinity", "imports",
    "packet", "pre_cuda_initialized", "calibration",
})


def _is_valid_science_harvest_status(status: str, *, has_science_payload: bool = False) -> bool:
    s = str(status or "").strip().lower()
    if s in HARVEST_SCIENCE_STATUSES:
        return True
    if bool(HARVEST_SCIENCE_GATE_RE.fullmatch(s)) and not any(
        tok in HARVEST_NON_SCIENCE_STATUS_TOKENS for tok in s.split("_")
    ):
        return True
    if (has_science_payload
            and s not in HARVEST_NON_SCIENCE_STATUSES
            and bool(HARVEST_CUSTOM_SCIENCE_STATUS_RE.fullmatch(s))
            and not any(tok in HARVEST_NON_SCIENCE_STATUS_TOKENS for tok in s.split("_"))):
        return True
    return False


def _is_empty_skeleton_value(val) -> bool:
    return val is None or val is False or val == "" or val == [] or val == {}


def _has_substantive_leaf(val, *, allow_bool: bool = False) -> bool:
    """Return True iff val contains at least one non-empty concrete value (rejects [{}], {a: []}, bool unless allowed)."""
    stack: list[tuple[object, int]] = [(val, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > 20:
            return False
        if cur is None or cur == "":
            continue
        if isinstance(cur, bool):
            if allow_bool:
                return True
            continue
        if isinstance(cur, (int, float)):
            return _is_finite_number(cur)
        if isinstance(cur, str):
            if cur.strip():
                return True
            continue
        if isinstance(cur, dict):
            for v in cur.values():
                stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for it in cur:
                stack.append((it, depth + 1))
    return False


def _has_substantive_science_payload(obj) -> bool:
    """Strict positive detector for custom science statuses: rejects hollow skeletons like results=[{}] or episodes=False."""
    sci_keys = HARVEST_SCIENCE_PAYLOAD_KEYS | HARVEST_SUBSTANTIVE_SCIENCE_EXTRA_KEYS
    stack: list[tuple[object, int, str | None]] = [(obj, 0, None)]
    while stack:
        cur, depth, parent_key = stack.pop()
        if depth > 20:
            return False
        if isinstance(cur, dict):
            has_ds_sibling = (
                depth == 1
                and parent_key in HARVEST_DATASET_META_CONTAINERS
                and any(
                    str(sk).strip().lower() in HARVEST_DATASET_META_SIBLINGS
                    and _has_substantive_leaf(sv)
                    for sk, sv in cur.items()
                )
            )
            for k, v in cur.items():
                kl = str(k).strip().lower()
                if kl in sci_keys:
                    if kl in HARVEST_SCALAR_COUNT_META_KEYS and isinstance(v, bool):
                        continue
                    is_top_dataset_count = (
                        has_ds_sibling
                        and kl in HARVEST_SCALAR_COUNT_META_KEYS
                        and type(v) is int
                        and v >= 0
                    )
                    if not is_top_dataset_count:
                        allow_b = kl in HARVEST_SCIENCE_BOOL_CONCLUSION_KEYS
                        if _has_substantive_leaf(v, allow_bool=allow_b):
                            return True
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1, kl))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1, None))
    return False


HARVEST_SCIENCE_BOOL_CONCLUSION_KEYS = frozenset({"gate0_passed", "duel_passed"})


def _has_nonempty_science_payload(obj) -> bool:
    """Iterative full-traversal detector (no index truncation) for non-empty scientific payload keys."""
    stack: list[tuple[object, int, str | None]] = [(obj, 0, None)]
    while stack:
        cur, depth, parent_key = stack.pop()
        if depth > 20:
            return True
        if isinstance(cur, dict):
            has_ds_sibling = (
                depth == 1
                and parent_key in HARVEST_DATASET_META_CONTAINERS
                and any(
                    str(sk).strip().lower() in HARVEST_DATASET_META_SIBLINGS
                    and _has_substantive_leaf(sv)
                    for sk, sv in cur.items()
                )
            )
            for k, v in cur.items():
                kl = str(k).strip().lower()
                if depth == 0 and kl in HARVEST_DATASET_LIST_FORBID_CONTAINERS and isinstance(v, list) and len(v) > 0:
                    return True
                if kl in HARVEST_SCIENCE_PAYLOAD_KEYS:
                    if kl in HARVEST_SCALAR_COUNT_META_KEYS and isinstance(v, bool):
                        return True
                    is_top_dataset_count = (
                        has_ds_sibling
                        and kl in HARVEST_SCALAR_COUNT_META_KEYS
                        and type(v) is int
                        and v >= 0
                    )
                    if not is_top_dataset_count and (
                        (kl in HARVEST_SCIENCE_BOOL_CONCLUSION_KEYS and isinstance(v, bool))
                        or not _is_empty_skeleton_value(v)
                    ):
                        return True
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1, kl))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1, None))
    return False


def _find_partial_science_keys(obj) -> list[str]:
    """Iterative full-traversal detector for non-empty partial training/evaluation artifact keys."""
    found: set[str] = set()
    stack: list[tuple[object, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > 20:
            found.add("<depth_exceeded>")
            continue
        if isinstance(cur, dict):
            for k, v in cur.items():
                kl = str(k).strip().lower()
                if kl in HARVEST_PARTIAL_SCIENCE_KEYS and not _is_empty_skeleton_value(v):
                    found.add(kl)
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
    return sorted(found)


def _find_science_failure_field(obj) -> str | None:
    """Iterative full-traversal detector for any non-empty failure or child crash indicator."""
    stack: list[tuple[object, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > 20:
            return "<depth_exceeded>"
        if isinstance(cur, dict):
            for k, v in cur.items():
                kl = str(k).strip().lower()
                if kl in HARVEST_SCIENCE_FAILURE_KEYS and not _is_empty_skeleton_value(v):
                    return kl
                if kl == "trace" and ((isinstance(v, str) and bool(v.strip())) or (isinstance(v, dict) and bool(v))):
                    return kl
                if kl in HARVEST_RC_FAILURE_KEYS and not (type(v) is int and v == 0):
                    return kl
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
    return None


def _has_verified_crash_evidence(hobj: dict, hstat: str) -> bool:
    """Require explicit non-zero exit code + Traceback stack + error detail before settling partial crash harvests."""
    if hstat not in {"infrastructure", "failed"}:
        return False
    if not any(type(hobj.get(rk)) is int and hobj.get(rk) != 0 for rk in HARVEST_RC_FAILURE_KEYS):
        return False
    has_trace = any(
        isinstance(hobj.get(tk), str) and "Traceback" in hobj.get(tk)
        for tk in ("trace", "traceback")
    )
    if not has_trace:
        return False
    for err_v in (hobj.get("child_error"), hobj.get("error")):
        if isinstance(err_v, str) and bool(err_v.strip()):
            return True
        if isinstance(err_v, dict) and any(
            isinstance(err_v.get(ek), str) and bool(err_v[ek].strip())
            for ek in ("trace", "traceback", "error", "message")
        ):
            return True
    return False


def _is_valid_storage_diagnostic(obj) -> bool:
    """Ensure early-stage 'storage' diagnostic contains only path/capacity metadata, never nested list/scientific payloads."""
    if obj is None:
        return True
    if not isinstance(obj, dict):
        return False
    stack: list[tuple[object, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > 4:
            return False
        if isinstance(cur, dict):
            for k, v in cur.items():
                if _is_empty_skeleton_value(v):
                    continue
                kl = str(k).strip().lower()
                if (kl in HARVEST_SCIENCE_PAYLOAD_KEYS or kl in HARVEST_PARTIAL_SCIENCE_KEYS
                        or kl in HARVEST_EARLY_FORBIDDEN_NESTED_KEYS
                        or kl.endswith(HARVEST_EARLY_FORBIDDEN_SUFFIXES)):
                    return False
                if depth == 0 and kl not in HARVEST_STORAGE_TOP_KEYS:
                    return False
                if isinstance(v, dict):
                    stack.append((v, depth + 1))
                elif isinstance(v, list):
                    return False
                elif v is not None and not isinstance(v, (bool, int, float, str)):
                    return False
                elif depth >= 2 and kl not in HARVEST_STORAGE_LEAF_KEYS:
                    return False
        else:
            return False
    return True


def _is_valid_disk_diagnostic(obj) -> bool:
    """Ensure early-stage 'disk' diagnostic only contains flat storage-capacity metadata records."""
    if obj is None:
        return True
    if isinstance(obj, (bool, int, float, str)):
        return True
    items = [obj] if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if items is None:
        return False
    for it in items:
        if not isinstance(it, dict):
            return False
        for k, v in it.items():
            kl = str(k).strip().lower()
            if kl not in HARVEST_STORAGE_LEAF_KEYS:
                return False
            if v is not None and not isinstance(v, (bool, int, float, str)):
                return False
    return True


def _is_valid_early_error_envelope(hobj: dict) -> bool:
    """Validate that early_stage_error envelope containers hold no hidden measurement/scientific fields."""
    if not _is_valid_storage_diagnostic(hobj.get("storage")):
        return False
    if not _is_valid_disk_diagnostic(hobj.get("disk")):
        return False
    stack: list[tuple[object, int]] = [(hobj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > 12:
            return False
        if isinstance(cur, dict):
            for k, v in cur.items():
                kl = str(k).strip().lower()
                if (depth >= 1
                        and (kl in HARVEST_EARLY_FORBIDDEN_NESTED_KEYS
                             or kl.endswith(HARVEST_EARLY_FORBIDDEN_SUFFIXES))
                        and not _is_empty_skeleton_value(v)):
                    return False
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for it in cur:
                if isinstance(it, (dict, list)):
                    stack.append((it, depth + 1))
    return True


def _extract_harvest_wall_seconds(hobj: dict, tid: str) -> tuple[float | None, object]:
    """Extract conservative max positive finite wall duration across supported top-level keys; fail-closed on malformed values."""
    positive_vals: list[float] = []
    first_raw: object = None
    saw_any = False
    for key in HARVEST_WALL_KEYS:
        if key not in hobj:
            continue
        raw = hobj[key]
        if not saw_any:
            first_raw = raw
            saw_any = True
        if raw is None:
            continue
        if not _is_finite_number(raw) or float(raw) < 0:
            raise ValueError(f"invalid non-finite or negative {key}={raw!r} for {tid}")
        fv = float(raw)
        if fv > 0.0:
            positive_vals.append(fv)
    return (max(positive_vals) if positive_vals else None), first_raw


def _extract_harvest_cpu_seconds(hobj: dict, tid: str) -> float | None:
    """Extract conservative max non-negative finite CPU duration across supported top-level keys; fail-closed on malformed values."""
    vals: list[float] = []
    for key in HARVEST_CPU_KEYS:
        if key not in hobj:
            continue
        raw = hobj[key]
        if raw is None:
            continue
        if not _is_finite_number(raw) or float(raw) < 0:
            raise ValueError(f"invalid non-finite or negative {key}={raw!r} for {tid}")
        vals.append(float(raw))
    return max(vals) if vals else None


def _is_finite_number(val) -> bool:
    import math
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _safe_isolated_workdir(repo_root: Path, raw: str, *, require_nested: bool = False) -> tuple[bool, Path | None, str]:
    from pathlib import PureWindowsPath

    iso = str(raw or "").strip()
    if not iso:
        return False, None, "isolated_workdir is empty"
    if "\\" in iso or re.match(r"^[A-Za-z]:", iso) or iso.startswith(("/", "\\")):
        return False, None, f"isolated_workdir must be a forward-slash relative path without drive/root: {iso!r}"
    p = Path(iso)
    wp = PureWindowsPath(iso)
    if (p.is_absolute() or p.drive or wp.is_absolute() or wp.drive or wp.root
            or ".." in p.parts or ".." in wp.parts):
        return False, None, f"isolated_workdir must be a relative path within repo without traversal: {iso!r}"
    if iso.strip().lower() in ("main", "origin/main"):
        return False, None, f"isolated_workdir forbids protected branch name: {iso!r}"
    repo_res = repo_root.resolve()
    try:
        resolved = (repo_res / p).resolve()
    except OSError as exc:
        return False, None, f"isolated_workdir unresolvable ({iso!r}): {exc}"
    if not resolved.is_relative_to(repo_res) or resolved == repo_res:
        return False, None, f"isolated_workdir escapes repo root: {iso!r}"
    rel_parts = resolved.relative_to(repo_res).parts
    if rel_parts and rel_parts[0].lower() == ".git":
        return False, None, f"isolated_workdir forbids .git metadata path: {iso!r}"
    if require_nested and resolved.parent == repo_res:
        return False, None, f"isolated_workdir must be nested below repo root (cannot expose repo root as parent): {iso!r}"
    return True, resolved, ""


def _opt_from_argv(argv: list[str], flag: str) -> str:
    for i, tok in enumerate(argv or []):
        if tok == flag and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return ""


def _resolve_task_local_json(argv: list[str], repo_root: Path) -> Path | None:
    raw = _opt_from_argv(argv, "--local-json")
    if not raw:
        rjson = _opt_from_argv(argv, "--remote-json")
        rdir = _opt_from_argv(argv, "--dir")
        if rjson and rdir:
            raw = str(Path(rdir) / "results" / Path(rjson).name)
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (repo_root / p)


def _read_g1_remote_duration(repo_root: Path, task_id: str, rk: str, expected_sha: str) -> tuple[str | None, float | None]:
    """Read verified remote duration_sec ONLY when REMOTE_JOB_HARVESTED binds exact task + sha256 + job_id."""
    job_id: str | None = None
    log_p = QUEUE_DIR / "gpu_task_logs" / f"{task_id}.log"
    if log_p.is_file():
        try:
            for line in log_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if "REMOTE_JOB_HARVESTED" not in line:
                    continue
                m_task = re.search(r"\btask=([^\s]+)", line)
                m_sha = re.search(r"\bsha256=([0-9a-fA-F]{64})\b", line)
                m_job = re.search(r"\bjob_id=([^\s]+)", line)
                if (m_task and m_task.group(1) == rk
                        and m_sha and m_sha.group(1).lower() == expected_sha.lower()
                        and m_job):
                    job_id = m_job.group(1).strip()
        except OSError:
            pass
    if not job_id:
        return None, None
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_root), "show",
             f"refs/colab_remote/results/{job_id}:colab_bridge/results/{job_id}/status.json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            st = json.loads(r.stdout)
            if isinstance(st, dict) and st.get("job_id") == job_id:
                dur = st.get("duration_sec")
                if _is_finite_number(dur) and float(dur) > 0:
                    return job_id, float(dur)
    except Exception:
        pass
    return job_id, None


_STD_BRIDGE_RK_FIND_RE_HOST = re.compile(r"(?<![\w-])NV[1-9]\d*-\d{2,}-general-[a-z]+-\d{4,}-[0-9a-f]{10}(?![\w-])")


def _note_is_ambiguous_for_request(note: str, rk: str, known_rks=None) -> bool:
    """Return True if note word-boundary references any other standard or registered Bridge request besides rk."""
    if not note:
        return False
    for hit in _STD_BRIDGE_RK_FIND_RE_HOST.findall(note):
        if hit != rk:
            return True
    if known_rks:
        for other in known_rks:
            if isinstance(other, str) and other and other != rk and other in note:
                if re.search(r"(?<![\w-])" + re.escape(other) + r"(?![\w-])", note):
                    return True
    return False


def _task_belongs_strictly_to_request(t: dict, rk: str, *, known_rks=None) -> bool:
    """Match by explicit argv_task / codex_general.request or unambiguous custom-slug + word-bounded note."""
    if not isinstance(t, dict):
        return False
    argv_task = str(t.get("argv_task") or "").strip()
    cg = t.get("codex_general")
    if cg is not None and not isinstance(cg, dict):
        return False
    cg_req = str(cg.get("request") or "").strip() if isinstance(cg, dict) else ""
    if argv_task and cg_req and argv_task != cg_req:
        return False
    if argv_task == rk or cg_req == rk:
        return True
    if cg_req:
        return False
    if argv_task and (
        bool(_STD_BRIDGE_RK_RE_HOST.fullmatch(argv_task))
        or (known_rks is not None and argv_task in known_rks)
    ):
        return False
    note_s = str(t.get("note") or "")
    pat = re.compile(r"(?<![\w-])" + re.escape(rk) + r"(?![\w-])")
    if not pat.search(note_s):
        return False
    if _note_is_ambiguous_for_request(note_s, rk, known_rks):
        return False
    return True


def _verify_harvest_reply_files(
    rk: str,
    row: dict,
    job: dict,
    *,
    science: bool,
    legacy_done_null_cost: bool = False,
    require_attempt_id: bool = True,
) -> dict:
    """Validate promoted parent + attempt reply.json files against Bridge state for harvest settlement and replay."""
    null_cost_reply_override = False
    verified_attempt_reply_sha: str | None = None
    ignored_truncated_attempt_sha: str | None = None
    reply_reported_cpu_s: float = 0.0
    reply_reported_gpu_h: float = 0.0
    saw_valid_reply_obj = False
    req_file_raw_pre = job.get("request")
    stored_rsha_pre = job.get("reply_sha256")
    has_stored_rsha_pre = isinstance(stored_rsha_pre, str) and bool(stored_rsha_pre.strip())
    att_pre = job.get("attempt_id")
    if require_attempt_id and (not isinstance(att_pre, str) or not att_pre.strip() or row.get("attempt_id") != att_pre):
        raise ValueError(f"harvest reconcile for {rk} requires matching non-empty attempt_id on row and job")
    if (has_stored_rsha_pre or legacy_done_null_cost) and not req_file_raw_pre:
        kind_lbl = "science" if science else "infrastructure"
        raise ValueError(
            f"{kind_lbl} harvest for {rk} has recorded reply_sha256 but missing request path; does not qualify for null-cost override"
        )
    if legacy_done_null_cost and not has_stored_rsha_pre:
        raise ValueError(f"infrastructure harvest for {rk} legacy_done_null_cost requires recorded reply_sha256")
    if req_file_raw_pre:
        req_fp_pre = Path(req_file_raw_pre)
        parent_rp_pre = req_fp_pre.with_name("reply.json")
        att_root_pre = req_fp_pre.parent / "attempts"
        att_replies_pre = sorted(att_root_pre.glob("*/reply.json")) if att_root_pre.is_dir() else []
        parent_raw_pre: bytes | None = None
        if has_stored_rsha_pre:
            if not parent_rp_pre.is_file() or parent_rp_pre.resolve() != parent_rp_pre:
                kind_lbl = "science" if science else "infrastructure"
                raise ValueError(
                    f"{kind_lbl} harvest for {rk} promoted reply.json missing or reply_sha256 mismatch; does not qualify for null-cost override"
                )
            try:
                parent_raw_pre = parent_rp_pre.read_bytes()
            except OSError:
                kind_lbl = "science" if science else "infrastructure"
                raise ValueError(
                    f"{kind_lbl} harvest for {rk} promoted reply.json unreadable; does not qualify for null-cost override"
                ) from None
            if hashlib.sha256(parent_raw_pre).hexdigest() != stored_rsha_pre.strip().lower():
                kind_lbl = "science" if science else "infrastructure"
                raise ValueError(
                    f"{kind_lbl} harvest for {rk} promoted reply.json missing or reply_sha256 mismatch; does not qualify for null-cost override"
                )
        existing_r_pre = [
            p for p in (parent_rp_pre, *att_replies_pre)
            if p.is_file() or (p == parent_rp_pre and parent_raw_pre is not None)
        ]
        if existing_r_pre and (not isinstance(att_pre, str) or not att_pre.strip() or row.get("attempt_id") != att_pre):
            raise ValueError(f"harvest reconcile for {rk} requires matching non-empty attempt_id on row and job")
        is_unpromoted_rc_fail_pre = (
            (not has_stored_rsha_pre)
            and (not parent_rp_pre.is_file())
            and job.get("rc") not in (None, 0)
        )
        if existing_r_pre:
            def _no_dup_pairs(pairs):
                out = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"duplicate JSON key {k!r}")
                    out[k] = v
                return out

            ev_dig_pre = row.get("evidence_digest")
            kind_pre = row.get("kind")
            pkt_status_pre, expected_pkt_pre = _extract_expected_request_packet_sha(req_fp_pre)
            if pkt_status_pre == "error":
                kind_lbl = "science" if science else "infrastructure"
                raise ValueError(
                    f"{kind_lbl} harvest for {rk} cannot verify packet_sha256 ({expected_pkt_pre}); does not qualify for null-cost override"
                )
            expected_fields_pre = {
                "attempt_id": att_pre,
                "evidence_digest": ev_dig_pre,
                "kind": kind_pre,
            }
            att_valid_pre = (
                all(isinstance(v, str) and bool(v.strip()) for v in expected_fields_pre.values())
                and (job.get("kind") in (None, kind_pre))
            )
            if science:
                allowed_outcomes = {"completed"}
            elif legacy_done_null_cost:
                allowed_outcomes = {"infrastructure", "not_run"}
            else:
                allowed_outcomes = {"infrastructure", "not_run", "completed"}
            all_valid_override = att_valid_pre
            seen_reply_cpus: list[float] = []
            seen_reply_gpus: list[float] = []
            first_norm_pre: dict | None = None
            for rp in existing_r_pre:
                if not all_valid_override:
                    break
                is_parent_rp = rp == parent_rp_pre
                if not is_parent_rp and rp.parent.name != att_pre:
                    all_valid_override = False
                    break
                try:
                    if is_parent_rp and parent_raw_pre is not None:
                        rp_bytes = parent_raw_pre
                    else:
                        if rp.resolve() != rp:
                            all_valid_override = False
                            break
                        rp_bytes = rp.read_bytes()
                    robj = json.loads(rp_bytes.decode("utf-8-sig"), object_pairs_hook=_no_dup_pairs)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if is_unpromoted_rc_fail_pre and not is_parent_rp and rp.parent.name == att_pre:
                        trunc_parsed = _parse_genuine_eof_truncated_json(
                            rp_bytes,
                            forbid_positive_gpuh=False,
                            expected_identity={
                                "id": rk,
                                "attempt_id": att_pre,
                                "evidence_digest": ev_dig_pre,
                                "kind": kind_pre,
                                "packet_sha256": expected_pkt_pre if pkt_status_pre == "ok" else None,
                                "allowed_outcomes": allowed_outcomes,
                            },
                        )
                        if trunc_parsed is not None:
                            ignored_truncated_attempt_sha = hashlib.sha256(rp_bytes).hexdigest()
                            if trunc_parsed["completed_gpuh"] is not None:
                                seen_reply_gpus.append(trunc_parsed["completed_gpuh"])
                            if trunc_parsed["completed_cpu_seconds"] is not None:
                                seen_reply_cpus.append(trunc_parsed["completed_cpu_seconds"])
                            continue
                    all_valid_override = False
                    break
                except (OSError, ValueError):
                    all_valid_override = False
                    break
                rgen = robj.get("general") if isinstance(robj, dict) else None
                fields_ok = isinstance(robj, dict) and all(
                    (robj.get(fk) == fexp) if is_parent_rp else (robj.get(fk) in (None, "", fexp))
                    for fk, fexp in expected_fields_pre.items()
                )
                pkt_ok_pre = (
                    pkt_status_pre != "ok"
                    or not isinstance(rgen, dict)
                    or rgen.get("packet_sha256") in (None, "")
                    or rgen.get("packet_sha256") == expected_pkt_pre
                )
                id_ok = (
                    fields_ok
                    and robj.get("id") == rk
                    and isinstance(rgen, dict)
                    and rgen.get("role") == "execution"
                    and rgen.get("outcome") in allowed_outcomes
                    and pkt_ok_pre
                    and (not legacy_done_null_cost or (robj.get("verdict") == "BLOCKED" and robj.get("gpuh") is None))
                )
                if not id_ok:
                    all_valid_override = False
                    break
                norm_rp = {**robj, **expected_fields_pre, **({"gpuh": None} if "gpuh" not in robj else {})}
                if first_norm_pre is None:
                    first_norm_pre = norm_rp
                elif norm_rp != first_norm_pre:
                    all_valid_override = False
                    break
                rgpu = robj.get("gpuh")
                if rgpu is not None:
                    if not _is_finite_number(rgpu) or float(rgpu) < 0:
                        all_valid_override = False
                        break
                    if float(rgpu) > 0:
                        seen_reply_gpus.append(float(rgpu))
                rcpu = rgen.get("cpu_seconds")
                if rcpu is not None:
                    if not _is_finite_number(rcpu) or float(rcpu) < 0:
                        all_valid_override = False
                        break
                    if float(rcpu) > 0:
                        seen_reply_cpus.append(float(rcpu))
                saw_valid_reply_obj = True
                if not has_stored_rsha_pre and not is_parent_rp:
                    verified_attempt_reply_sha = hashlib.sha256(rp_bytes).hexdigest()
            if not all_valid_override or (legacy_done_null_cost and not saw_valid_reply_obj):
                kind_lbl = "science" if science else "infrastructure"
                raise ValueError(
                    f"{kind_lbl} harvest for {rk} already produced reply.json that does not qualify for null-cost override; use normal collect"
                )
            if saw_valid_reply_obj or ignored_truncated_attempt_sha is not None:
                null_cost_reply_override = True
            if seen_reply_cpus:
                reply_reported_cpu_s = max(seen_reply_cpus)
            if seen_reply_gpus:
                reply_reported_gpu_h = max(seen_reply_gpus)
        elif legacy_done_null_cost:
            raise ValueError(f"infrastructure harvest for {rk} legacy_done_null_cost missing promoted reply.json")
    return {
        "null_cost_reply_override": null_cost_reply_override,
        "verified_attempt_reply_sha": verified_attempt_reply_sha,
        "ignored_truncated_attempt_sha": ignored_truncated_attempt_sha,
        "reply_reported_cpu_s": reply_reported_cpu_s,
        "reply_reported_gpu_h": reply_reported_gpu_h,
        "saw_valid_reply_obj": saw_valid_reply_obj,
    }


def _verify_harvest_actual_cost_candidate(
    st: dict, rk: str, repo_root: Path, qdata: dict, *, science: bool = False
) -> tuple[dict, dict, dict]:
    """Machine-verify a reconcile_needed execution request that already harvested a terminal infrastructure failure."""
    row = (st.get("by_request_key") or {}).get(rk)
    if not isinstance(row, dict):
        raise ValueError(f"unknown Bridge request key: {rk}")
    mid = row.get("primary_mail")
    job = (st.get("jobs") or {}).get(mid) if mid else None
    if not isinstance(job, dict):
        raise ValueError(f"missing primary job record for request key: {rk}")
    legacy_done_null_cost = (
        (not science)
        and row.get("status") == "done"
        and job.get("status") == "done"
        and row.get("verdict") == "BLOCKED"
        and job.get("verdict") == "BLOCKED"
        and row.get("actual_gpuh") is None
        and job.get("actual_gpuh") is None
        and row.get("reconciled_harvest") is None
        and row.get("reconciled_science_harvest") is None
        and job.get("reconciled_harvest") is None
        and job.get("reconciled_science_harvest") is None
        and row.get("zero_side_effect_archived") is not True
        and job.get("zero_side_effect_archived") is not True
        and isinstance(job.get("reply_sha256"), str)
        and bool(job.get("reply_sha256").strip())
    )
    if not legacy_done_null_cost and (row.get("status") != "reconcile_needed" or job.get("status") != "reconcile_needed"):
        raise ValueError(
            f"request {rk} is not reconcile_needed (row={row.get('status')!r}, job={job.get('status')!r})"
        )
    rep_info = _verify_harvest_reply_files(
        rk, row, job, science=science, legacy_done_null_cost=legacy_done_null_cost, require_attempt_id=True
    )
    null_cost_reply_override = rep_info["null_cost_reply_override"]
    verified_attempt_reply_sha = rep_info["verified_attempt_reply_sha"]
    ignored_truncated_attempt_sha = rep_info["ignored_truncated_attempt_sha"]
    reply_reported_cpu_s = rep_info["reply_reported_cpu_s"]
    reply_reported_gpu_h = rep_info["reply_reported_gpu_h"]
    preserved_row_gpuh: float | None = None
    if row.get("actual_gpuh") is not None or job.get("actual_gpuh") is not None:
        if not null_cost_reply_override:
            raise ValueError(f"request {rk} already has actual_gpuh recorded; refusing overwrite")
        r_ag = row.get("actual_gpuh")
        j_ag = job.get("actual_gpuh")
        if r_ag is not None and (not _is_finite_number(r_ag) or float(r_ag) < 0):
            raise ValueError(f"request {rk} has invalid preserved actual_gpuh={r_ag!r}")
        if j_ag is not None and (not _is_finite_number(j_ag) or float(j_ag) < 0):
            raise ValueError(f"request {rk} has invalid preserved job actual_gpuh={j_ag!r}")
        if r_ag is not None and j_ag is not None and abs(float(r_ag) - float(j_ag)) > 1e-6:
            raise ValueError(f"request {rk} preserved actual_gpuh mismatch between row and job")
        if r_ag is not None and j_ag is not None:
            preserved_row_gpuh = max(float(r_ag), float(j_ag))
        else:
            preserved_row_gpuh = float(r_ag if r_ag is not None else j_ag)
    for pkey in ("pid", "worker_pid"):
        pv = job.get(pkey)
        if pv is not None:
            raise ValueError(f"request {rk} still has uncleared local {pkey}={pv!r}")

    tasks = qdata.get("tasks") if isinstance(qdata, dict) else None
    if not isinstance(tasks, list):
        raise ValueError("gpu_tasks.json unreadable")
    known_rks_map = st.get("by_request_key") if isinstance(st.get("by_request_key"), dict) else {}
    rk_note_pat = re.compile(r"(?<![\w-])" + re.escape(rk) + r"(?![\w-])")
    for t_chk in tasks:
        if not isinstance(t_chk, dict):
            continue
        av_chk = str(t_chk.get("argv_task") or "").strip()
        cg_chk = t_chk.get("codex_general")
        cg_r_chk = str(cg_chk.get("request") or "").strip() if isinstance(cg_chk, dict) else ""
        note_chk = str(t_chk.get("note") or "")
        via_note_chk = (
            not cg_r_chk
            and av_chk != rk
            and not (av_chk and (av_chk in known_rks_map or bool(_STD_BRIDGE_RK_RE_HOST.fullmatch(av_chk))))
            and bool(rk_note_pat.search(note_chk))
        )
        touches_rk = av_chk == rk or cg_r_chk == rk or via_note_chk
        if touches_rk and (
            (cg_chk is not None and not isinstance(cg_chk, dict))
            or (av_chk and cg_r_chk and av_chk != cg_r_chk)
        ):
            raise ValueError(
                f"conflicting authoritative queue task {t_chk.get('id')} for {rk} "
                f"(argv_task={av_chk!r}, codex_general.request={cg_r_chk!r}); refusing partial settlement"
            )
        if via_note_chk and _note_is_ambiguous_for_request(note_chk, rk, known_rks_map):
            raise ValueError(
                f"ambiguous note-bound queue task {t_chk.get('id')} references multiple requests alongside {rk}; refusing settlement"
            )
    matching = [
        t for t in tasks
        if isinstance(t, dict) and _task_belongs_strictly_to_request(t, rk, known_rks=known_rks_map)
    ]
    if not matching:
        raise ValueError(f"no GPU queue task strictly bound to {rk}; use zero-cost path only if verified unsubmitted")

    # Prevent cross-request double-claiming of the same queue task_id
    claimed_tids: dict[str, str] = {}
    for other_rk, other_row in (st.get("by_request_key") or {}).items():
        if other_rk == rk or not isinstance(other_row, dict):
            continue
        for field_name in ("reconciled_harvest", "reconciled_science_harvest"):
            rh_other = other_row.get(field_name)
            if isinstance(rh_other, dict):
                for c_tid in rh_other.get("task_ids") or []:
                    claimed_tids[str(c_tid)] = str(other_rk)

    if science:
        # Pre-check collect-harvest invariants BEFORE writing reconciled_science_harvest so Bridge and controller never split-brain.
        sci_att_id = job.get("attempt_id")
        if not isinstance(sci_att_id, str) or not sci_att_id.strip() or row.get("attempt_id") != sci_att_id:
            raise ValueError(f"science harvest for {rk} requires matching non-empty attempt_id on row and job")
        iso_wd_raw = str((job.get("contract") or {}).get("isolated_workdir") or "").strip()
        ok_wd, wd_res, wd_err = _safe_isolated_workdir(repo_root, iso_wd_raw)
        if not ok_wd or wd_res is None:
            raise ValueError(f"science harvest for {rk} requires valid contract.isolated_workdir: {wd_err}")
        if wd_res != (repo_root.resolve() / Path(iso_wd_raw)):
            raise ValueError(f"science harvest isolated_workdir is redirected for {rk}: {iso_wd_raw}")
        req_file_raw = job.get("request")
        if req_file_raw:
            req_fp = Path(req_file_raw)
            start_fp = req_fp.parent / "start.json"
            if not start_fp.is_file() or start_fp.resolve() != start_fp:
                raise ValueError(f"science harvest for {rk} requires started execution marker start.json")
            att_reply = req_fp.parent / "attempts" / sci_att_id / "reply.json"
            if (att_reply.is_file() or req_fp.with_name("reply.json").is_file()) and not null_cost_reply_override:
                raise ValueError(f"science harvest for {rk} already produced reply.json; use normal collect")
    else:
        sci_att_id = None
        wd_res = None

    total_billed_s = 0.0
    total_cpu_s = 0.0
    task_proofs: list[dict] = []
    seen_tids_in_req: set[str] = set()
    for t in matching:
        reported_cpu_s = None
        tid = str(t.get("id") or "")
        if not tid:
            raise ValueError(f"matched queue task for {rk} missing task id")
        if tid in seen_tids_in_req:
            raise ValueError(f"duplicate queue task_id {tid} in gpu_tasks.json for {rk}")
        seen_tids_in_req.add(tid)
        if tid in claimed_tids:
            raise ValueError(f"queue task {tid} already reconciled by another request {claimed_tids[tid]}")
        allowed_q_statuses = ("done",) if science else ("done", "failed")
        if t.get("status") not in allowed_q_statuses or t.get("reconcile_needed") is True:
            raise ValueError(
                f"queue task {tid} for {rk} is not a clean terminal {'/'.join(allowed_q_statuses)} row "
                f"(status={t.get('status')!r}, reconcile_needed={t.get('reconcile_needed')!r})"
            )
        prev_queue_ag = t.get("actual_gpuh")
        if prev_queue_ag is not None:
            if not science and not null_cost_reply_override:
                raise ValueError(f"queue task {tid} already has actual_gpuh={prev_queue_ag!r}; refusing overwrite")
            if not _is_finite_number(prev_queue_ag) or float(prev_queue_ag) <= 0:
                raise ValueError(f"queue task {tid} has invalid pre-existing actual_gpuh={prev_queue_ag!r}")
        if science:
            recs_check = t.get("attempt_records") or []
            last_rec = recs_check[-1] if isinstance(recs_check, list) and recs_check and isinstance(recs_check[-1], dict) else None
            if last_rec is None or type(last_rec.get("rc")) is not int or last_rec.get("rc") != 0:
                raise ValueError(f"science harvest for {tid} requires terminal attempt_records[-1] with integer rc == 0")
            t_att = t.get("attempts")
            if type(t_att) is not int or t_att <= 0:
                raise ValueError(f"science harvest for {tid} requires positive integer attempts")
            if type(last_rec.get("attempt")) is not int or last_rec.get("attempt") != t_att:
                raise ValueError(
                    f"science harvest for {tid} attempt_records[-1].attempt={last_rec.get('attempt')!r} != attempts={t_att!r}"
                )
            cg_obj = t.get("codex_general")
            if isinstance(cg_obj, dict) and cg_obj.get("attempt"):
                if cg_obj.get("attempt") != job.get("attempt_id") or cg_obj.get("attempt") != row.get("attempt_id"):
                    raise ValueError(f"queue task {tid} codex_general.attempt mismatches Bridge request attempt_id")
        argv = t.get("argv") if isinstance(t.get("argv"), list) else []
        if not argv or not all(isinstance(tok, str) for tok in argv):
            raise ValueError(f"queue task {tid} has invalid argv")
        opts = [part.split("=", 1)[0] for part in argv]
        if any(opts.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
            raise ValueError(f"queue task {tid} has duplicate output flags in argv")
        lj = _resolve_task_local_json(argv, repo_root)
        if lj is None:
            raise ValueError(f"queue task {tid} missing --local-json path")
        try:
            repo_res = repo_root.resolve()
            lj_res = lj.resolve()
        except OSError as exc:
            raise ValueError(f"harvest path unresolvable for {tid}: {exc}") from None
        if not lj_res.is_relative_to(repo_res) or lj_res == repo_res:
            raise ValueError(f"harvest path escapes repository for {tid}: {lj}")
        if science and (wd_res is None or not lj_res.is_relative_to(wd_res)):
            raise ValueError(f"science harvest path {lj} is outside contract isolated_workdir {wd_res}")
        pend = lj.with_name(lj.name + ".pending")
        if os.path.lexists(pend):
            raise ValueError(f"queue task {tid} still has active reservation: {pend}")
        hstat_source = "status"
        partial_keys: list[str] = []
        if not science and t.get("status") == "failed" and not str(t.get("result_sha256") or "").strip() and not os.path.lexists(lj):
            sha = ""
            hstat = "failed"
            wall_s = None
            raw_wall = None
            reported_cpu_s = None
        else:
            if not lj.is_file() or lj_res != lj:
                raise ValueError(f"harvest file missing or redirected for {tid}: {lj}")
            raw = lj.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            expected_sha = str(t.get("result_sha256") or "").lower()
            if not expected_sha or sha != expected_sha:
                raise ValueError(f"harvest sha256 mismatch for {tid}: disk={sha[:12]} != queue={expected_sha[:12]}")
            hobj = _load_json_object_strict(raw, f"harvest JSON for {tid}")
            cg_dict = t.get("codex_general") if isinstance(t.get("codex_general"), dict) else {}
            if science:
                row_topic = str(row.get("topic") or "").strip()
                strict_cg_bound = (
                    bool(row_topic)
                    and t.get("argv_task") == rk
                    and cg_dict.get("topic") == row_topic
                    and cg_dict.get("request") == rk
                    and cg_dict.get("attempt") == sci_att_id
                )
                if "request" in hobj:
                    if hobj["request"] != rk:
                        raise ValueError(f"science harvest JSON request mismatches {rk!r} for {tid} (got {hobj['request']!r})")
                elif not strict_cg_bound:
                    raise ValueError(f"science harvest JSON for {tid} omits request without strict codex_general binding")
                if "attempt" in hobj:
                    if hobj["attempt"] != sci_att_id:
                        raise ValueError(
                            f"science harvest JSON attempt={hobj['attempt']!r} mismatches Bridge attempt_id={sci_att_id!r} for {tid}"
                        )
                elif not strict_cg_bound:
                    raise ValueError(f"science harvest JSON for {tid} omits attempt without strict codex_general binding")
                hstat = str(hobj.get("status") or "").strip().lower()
                if _is_valid_science_harvest_status(hstat):
                    hstat_source = "status"
                else:
                    has_sci_payload = _has_substantive_science_payload(hobj)
                    if _is_valid_science_harvest_status(hstat, has_science_payload=has_sci_payload):
                        hstat_source = "science_payload_status"
                    else:
                        raise ValueError(
                            f"science harvest status for {tid} is {hstat!r}; must be an explicit supported scientific "
                            "terminal status (or a valid non-error custom stage status backed by substantive scientific payload)"
                        )
                if "completed" in hobj and hobj["completed"] is not None and hobj["completed"] is not True:
                    raise ValueError(
                        f"science harvest JSON for {tid} contradicts completion with completed={hobj['completed']!r}"
                    )
                bad_fail_k = _find_science_failure_field(hobj)
                if bad_fail_k is not None:
                    raise ValueError(
                        f"science harvest JSON for {tid} contains contradictory failure field {bad_fail_k!r}"
                    )
            else:
                hreq = hobj.get("request")
                cg_bound = cg_dict.get("request") == rk and t.get("argv_task") == rk
                if isinstance(hreq, str):
                    if hreq != rk:
                        raise ValueError(f"harvest JSON must explicitly bind request={rk!r} for {tid} (got {hreq!r})")
                elif hreq is not None or not cg_bound:
                    raise ValueError(f"harvest JSON must explicitly bind request={rk!r} for {tid} (got {hreq!r})")
                hstat = str(hobj.get("status") or "").strip().lower()
                if hobj.get("completed") is True or _has_nonempty_science_payload(hobj):
                    raise ValueError(
                        f"harvest JSON for {tid} contains completed=True or non-empty scientific payload; "
                        "refusing infrastructure archival without scientific acceptance"
                    )
                partial_keys = _find_partial_science_keys(hobj)
                if not hstat:
                    stage_val = str(hobj.get("stage") or "").strip().lower()
                    err_val = hobj.get("error")
                    unknown_nonempty = [
                        k for k, v in hobj.items()
                        if str(k) not in HARVEST_EARLY_ERROR_ENVELOPE_KEYS and not _is_empty_skeleton_value(v)
                    ]
                    if (stage_val in HARVEST_INFRA_EARLY_STAGES
                            and isinstance(err_val, str) and bool(err_val.strip())
                            and not bool(hobj.get("completed"))
                            and not partial_keys
                            and _is_valid_early_error_envelope(hobj)
                            and not unknown_nonempty):
                        hstat = "infrastructure"
                        hstat_source = "early_stage_error"
                if hstat not in HARVEST_INFRA_STATUSES:
                    raise ValueError(
                        f"harvest status for {tid} is {hstat!r}; only {sorted(HARVEST_INFRA_STATUSES)} "
                        "infrastructure/failure harvests may be reconciled without full scientific acceptance"
                    )
                if partial_keys and not _has_verified_crash_evidence(hobj, hstat):
                    raise ValueError(
                        f"harvest JSON for {tid} contains partial scientific artifacts ({partial_keys}) "
                        "without verified child crash evidence (child_rc!=0 + Traceback + error); "
                        "refusing infrastructure archival"
                    )
            wall_s, raw_wall = _extract_harvest_wall_seconds(hobj, tid)
            reported_cpu_s = _extract_harvest_cpu_seconds(hobj, tid)

        node = str(t.get("node") or "")
        remote_job_id, remote_dur_s = (None, None)
        if node in ("colab-g1", "boden-4090d"):
            remote_job_id, remote_dur_s = _read_g1_remote_duration(repo_root, tid, rk, sha)

        raw_attempts = t.get("attempts")
        cur_attempt = (
            raw_attempts
            if isinstance(raw_attempts, int) and not isinstance(raw_attempts, bool) and raw_attempts > 0
            else None
        )
        candidates_s = [v for v in (wall_s, remote_dur_s) if v is not None and v > 0]
        raw_hist = t.get("history")
        if raw_hist is not None and not isinstance(raw_hist, list):
            raise ValueError(f"queue task {tid} for {rk} has malformed history")
        has_unbound_retry = any(
            (not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False)
            for ev in (raw_hist or [])
        )
        recs = t.get("attempt_records") or []
        if not isinstance(recs, list):
            raise ValueError(f"queue task {tid} for {rk} has malformed attempt_records")
        rec_walls: list[float] = []
        non_resumed_prior_walls: list[float] = []
        for r_idx, r in enumerate(recs):
            if not isinstance(r, dict):
                raise ValueError(f"queue task {tid} for {rk} has malformed attempt_record")
            rw = r.get("wall_s")
            if not (_is_finite_number(rw) and float(rw) > 0):
                continue
            w = float(rw)
            rec_walls.append(w)
            r_att = r.get("attempt")
            is_final_attempt = (
                r_idx == len(recs) - 1
                and cur_attempt is not None
                and isinstance(r_att, int)
                and not isinstance(r_att, bool)
                and r_att == cur_attempt
            )
            if not is_final_attempt and not (r.get("resumed") is True and not has_unbound_retry):
                non_resumed_prior_walls.append(w)
        # attempt_records[].wall_s includes local queue-wait time (e.g. G1/Colab pending wait), so for the final
        # execution attempt and same-job resumed polling windows (resumed=True without bound_resume=False) we trust
        # verified execution durations (wall_s / remote_dur_s). Non-resumed prior attempts (and unbound retries) are
        # conservatively summed so failed prior runs are never under-billed. Without verified durations, fall back to rec_walls.
        if candidates_s:
            billed_s = max(candidates_s) + sum(non_resumed_prior_walls)
        elif rec_walls:
            billed_s = sum(rec_walls)
        else:
            raise ValueError(
                f"cannot determine positive finite GPU duration for {tid} (wall_seconds={raw_wall!r}); "
                "zero-duration settlement is disallowed in reconcile-harvest"
            )
        if not _is_finite_number(billed_s) or billed_s <= 0:
            raise ValueError(f"non-positive or non-finite billed_seconds={billed_s!r} for {tid}")
        if (science or null_cost_reply_override) and prev_queue_ag is not None:
            prev_s = float(prev_queue_ag) * 3600.0
            if not _is_finite_number(prev_s) or prev_s <= 0:
                raise ValueError(f"non-finite or non-positive scaled pre-existing actual_gpuh={prev_queue_ag!r} for {tid}")
            billed_s = max(billed_s, prev_s)
        if not _is_finite_number(billed_s) or billed_s <= 0:
            raise ValueError(f"non-positive or non-finite billed_seconds={billed_s!r} for {tid}")
        if reported_cpu_s is not None:
            cpu_s = reported_cpu_s
            cpu_source = "reported"
        else:
            # Missing cpu_seconds must never be silently booked as 0.0; conservatively bill verified wall duration.
            cpu_s = billed_s
            cpu_source = "wall_clock_fallback"
        total_billed_s += billed_s
        total_cpu_s += cpu_s
        task_gpuh = max(1e-6, round(billed_s / 3600.0, 6))
        if (science or null_cost_reply_override) and prev_queue_ag is not None:
            from decimal import Decimal, ROUND_CEILING
            prev_dec = Decimal(str(prev_queue_ag))
            if Decimal(str(task_gpuh)) < prev_dec:
                task_gpuh = float(prev_dec.quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
        if not _is_finite_number(task_gpuh) or task_gpuh <= 0:
            raise ValueError(f"non-finite or non-positive settled actual_gpuh={task_gpuh!r} for {tid}")
        tp_entry = {
            "task_id": tid,
            "node": node,
            "remote_job_id": remote_job_id,
            "harvest_path": lj.relative_to(repo_root).as_posix() if lj.is_relative_to(repo_root) else str(lj),
            "harvest_sha256": sha,
            "harvest_status": hstat,
            "harvest_status_source": hstat_source,
            "wall_seconds": wall_s,
            "remote_duration_sec": remote_dur_s,
            "billed_seconds": round(billed_s, 3),
            "cpu_seconds": round(cpu_s, 6),
            "cpu_seconds_source": cpu_source,
            "actual_gpuh": task_gpuh,
        }
        if partial_keys:
            tp_entry["contains_partial_artifacts"] = True
            tp_entry["partial_artifact_keys"] = partial_keys
        task_proofs.append(tp_entry)

    from decimal import Decimal, ROUND_CEILING
    total_gpuh = max(1e-6, round(sum(p["actual_gpuh"] for p in task_proofs), 6))
    gpu_floor = max(
        (preserved_row_gpuh if preserved_row_gpuh is not None else 0.0),
        reply_reported_gpu_h,
    )
    if gpu_floor > 0.0:
        pres_ceil = float(Decimal(str(gpu_floor)).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
        if pres_ceil > total_gpuh:
            delta_gpuh = float((Decimal(str(pres_ceil)) - Decimal(str(total_gpuh))).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
            if delta_gpuh > 0:
                task_proofs[-1]["actual_gpuh"] = float((Decimal(str(task_proofs[-1]["actual_gpuh"])) + Decimal(str(delta_gpuh))).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
                total_gpuh = float(sum((Decimal(str(p["actual_gpuh"])) for p in task_proofs), Decimal("0")).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
    if reply_reported_cpu_s > total_cpu_s:
        total_cpu_s = reply_reported_cpu_s
    cpu_sources = {p["cpu_seconds_source"] for p in task_proofs}
    default_multi_status = "completed" if science else "infrastructure"
    proof = {
        "schema_version": 1,
        "mode": "science" if science else "infrastructure",
        "request": rk,
        "task_ids": [p["task_id"] for p in task_proofs],
        "harvest_sha256": task_proofs[0]["harvest_sha256"] if len(task_proofs) == 1 else "",
        "harvest_sha256_by_task": {p["task_id"]: p["harvest_sha256"] for p in task_proofs},
        "harvest_status": task_proofs[0]["harvest_status"] if len({p["harvest_status"] for p in task_proofs}) == 1 else default_multi_status,
        "billed_seconds": round(total_billed_s, 3),
        "cpu_seconds": round(total_cpu_s, 6),
        "cpu_seconds_source": next(iter(cpu_sources)) if len(cpu_sources) == 1 else "mixed",
        "actual_gpuh": total_gpuh,
        "tasks": task_proofs,
        "at": _now(),
    }
    if null_cost_reply_override:
        proof["null_cost_reply_override"] = True
    if legacy_done_null_cost:
        proof["legacy_done_null_cost"] = True
    if verified_attempt_reply_sha:
        proof["verified_attempt_reply_sha256"] = verified_attempt_reply_sha
    if ignored_truncated_attempt_sha:
        proof["ignored_truncated_attempt_reply_sha256"] = ignored_truncated_attempt_sha
    all_partial_keys = sorted({pk for p in task_proofs for pk in (p.get("partial_artifact_keys") or [])})
    if all_partial_keys:
        proof["contains_partial_artifacts"] = True
        proof["partial_artifact_keys"] = all_partial_keys
    return row, job, proof


def reconcile_harvest_actual_cost(
    rk: str,
    repo_root: Path,
    *,
    apply: bool = False,
    note: str = "",
    science: bool = False,
    upgrade_legacy_aliases: bool = False,
) -> dict:
    """Verify and (when apply=True) settle a reconcile_needed request using its harvested actual cost.

    Holds both QUEUE_DIR/gpu_tasks.lock and Bridge state lock on the SAME QUEUE_DIR to eliminate TOCTOU races
    and prevent cross-directory writes during isolated testing. Persistence across the two stores (Bridge state
    first, then gpu_tasks.json) is crash-recoverable via idempotent replay.
    When science=True, records proof under the isolated `reconciled_science_harvest` field so completed scientific
    outputs are never misclassified as infrastructure failures and must proceed through independent read-only accept.
    When upgrade_legacy_aliases=True, an already-settled legacy R7 proof that satisfies all R7 bounds and integrity
    checks but under-bills newly recognized wall_s/elapsed/cpu_s aliases is monotonically upgraded in-place with an
    immutable `legacy_alias_upgrades` delta audit record.
    """
    import copy

    rk = str(rk).strip()
    if not rk:
        raise ValueError("--request must be non-empty")
    store_p = QUEUE_DIR / "gpu_tasks.json"
    if not store_p.is_file():
        raise ValueError("gpu_tasks.json missing; cannot verify harvested actual cost")
    proof_field = "reconciled_science_harvest" if science else "reconciled_harvest"
    other_field = "reconciled_harvest" if science else "reconciled_science_harvest"
    queue_flag = "science_harvest_reconciled" if science else "harvest_reconciled"

    def _extract_r7_wall_and_cpu(hobj_l: dict, tid_l: str) -> tuple[float | None, float | None]:
        rw_l = hobj_l.get("wall_seconds")
        w_l: float | None = None
        if rw_l is not None:
            if not _is_finite_number(rw_l) or float(rw_l) < 0:
                raise ValueError(f"invalid non-finite or negative wall_seconds={rw_l!r} for {tid_l}")
            if float(rw_l) > 0:
                w_l = float(rw_l)
        rc_l = hobj_l.get("cpu_seconds")
        c_l: float | None = None
        if rc_l is not None:
            if not _is_finite_number(rc_l) or float(rc_l) < 0:
                raise ValueError(f"invalid non-finite or negative cpu_seconds={rc_l!r} for {tid_l}")
            c_l = float(rc_l)
        return w_l, c_l

    with _lock("gpu_tasks.lock", blocking=True) as got_qlock:
        if not got_qlock:
            raise RuntimeError("GPUQ_LOCK_TIMEOUT: could not acquire gpu_tasks.lock")
        qdata = _load_json_object_strict(store_p.read_bytes(), "gpu_tasks.json")

        def _validate_queue_rows(
            check_proof: dict,
            *,
            known_rks=None,
            skip_floor_checks: bool = False,
            allow_cost_raise_override: bool = False,
        ) -> dict[str, dict]:
            by_tid_local = {p["task_id"]: p for p in check_proof["tasks"]}
            matched: dict[str, dict] = {}
            allowed_q = ("done",) if science else ("done", "failed")
            allow_cost_raise = (
                science
                or bool(check_proof.get("null_cost_reply_override"))
                or bool(check_proof.get("legacy_alias_upgrades"))
                or allow_cost_raise_override
            )
            rk_note_pat_q = re.compile(r"(?<![\w-])" + re.escape(rk) + r"(?![\w-])")
            repo_res_q = repo_root.resolve()
            for t in qdata.get("tasks") or []:
                if not isinstance(t, dict):
                    continue
                av_q = str(t.get("argv_task") or "").strip()
                cg_q = t.get("codex_general")
                cg_rq = str(cg_q.get("request") or "").strip() if isinstance(cg_q, dict) else ""
                note_q = str(t.get("note") or "")
                via_note_q = (
                    not cg_rq
                    and av_q != rk
                    and not (av_q and ((known_rks is not None and av_q in known_rks) or bool(_STD_BRIDGE_RK_RE_HOST.fullmatch(av_q))))
                    and bool(rk_note_pat_q.search(note_q))
                )
                touches_rk_q = av_q == rk or cg_rq == rk or via_note_q
                if touches_rk_q and (
                    (cg_q is not None and not isinstance(cg_q, dict))
                    or (av_q and cg_rq and av_q != cg_rq)
                ):
                    raise ValueError(
                        f"queue sync conflicting authoritative task {t.get('id')} for {rk} "
                        f"(argv_task={av_q!r}, codex_general.request={cg_rq!r})"
                    )
                if via_note_q and _note_is_ambiguous_for_request(note_q, rk, known_rks):
                    raise ValueError(
                        f"queue sync ambiguous note-bound task {t.get('id')} references multiple requests alongside {rk}"
                    )
                tid = str(t.get("id") or "")
                if tid not in by_tid_local:
                    if _task_belongs_strictly_to_request(t, rk, known_rks=known_rks):
                        raise ValueError(f"queue sync unexpected unreconciled task {tid} for {rk}")
                    continue
                if tid in matched:
                    raise ValueError(f"queue sync duplicate task_id {tid} in gpu_tasks.json")
                p = by_tid_local[tid]
                if not _task_belongs_strictly_to_request(t, rk, known_rks=known_rks):
                    raise ValueError(f"queue sync identity mismatch for {tid}: does not belong to {rk}")
                if t.get("status") not in allowed_q or t.get("reconcile_needed") is True:
                    raise ValueError(f"queue sync status mismatch for {tid}: status={t.get('status')!r}")
                wall_q_s = 0.0
                cpu_rep_q_s: float | None = None
                argv_q = t.get("argv")
                if not isinstance(argv_q, list) or not argv_q or not all(isinstance(tok, str) for tok in argv_q):
                    raise ValueError(f"queue sync invalid argv for {tid}")
                opts_q = [part.split("=", 1)[0] for part in argv_q]
                if any(opts_q.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
                    raise ValueError(f"queue sync duplicate output flags in argv for {tid}")
                lj_q = _resolve_task_local_json(argv_q, repo_res_q)
                if lj_q is None:
                    raise ValueError(f"queue sync missing --local-json path for {tid}")
                pend_q = lj_q.with_name(lj_q.name + ".pending")
                if os.path.lexists(pend_q):
                    raise ValueError(f"queue sync task {tid} still has active reservation: {pend_q}")
                # Enforce internal proof SHA consistency across tasks[i], harvest_sha256_by_task, and top-level harvest_sha256.
                sha_map_q = check_proof.get("harvest_sha256_by_task")
                if not isinstance(sha_map_q, dict) or tid not in sha_map_q:
                    raise ValueError(f"queue sync proof missing harvest_sha256_by_task entry for {tid}")
                tp_sha_q = str(p.get("harvest_sha256") or "").strip().lower()
                map_sha_q = str(sha_map_q.get(tid) or "").strip().lower()
                if map_sha_q != tp_sha_q:
                    raise ValueError(f"queue sync proof harvest_sha256_by_task sha256 mismatch for {tid}")
                top_sha_q = str(check_proof.get("harvest_sha256") or "").strip().lower()
                if len(check_proof["tasks"]) == 1:
                    if top_sha_q != tp_sha_q:
                        raise ValueError(f"queue sync proof top-level harvest_sha256 sha256 mismatch for {tid}")
                elif top_sha_q != "":
                    raise ValueError(f"queue sync multi-task proof must have empty top-level harvest_sha256")
                if (t.get("status") == "done" or str(t.get("result_sha256") or "").strip() or tp_sha_q):
                    if str(t.get("result_sha256") or "").strip().lower() != tp_sha_q:
                        raise ValueError(f"queue sync sha256 mismatch for {tid}")
                    exp_hsha_q = tp_sha_q
                    if not exp_hsha_q:
                        raise ValueError(f"queue sync missing harvest_sha256 for {tid}")
                    hp_q = p.get("harvest_path")
                    if not isinstance(hp_q, str) or not hp_q:
                        raise ValueError(f"queue sync missing harvest_path for {tid}")
                    fp_q = Path(hp_q) if Path(hp_q).is_absolute() else (repo_res_q / hp_q)
                    if (not fp_q.is_file() or fp_q.resolve() != fp_q
                            or not fp_q.resolve().is_relative_to(repo_res_q)):
                        raise ValueError(f"queue sync harvest file missing or redirected for {tid}")
                    raw_q_bytes = fp_q.read_bytes()
                    if hashlib.sha256(raw_q_bytes).hexdigest() != exp_hsha_q:
                        raise ValueError(f"queue sync harvest file sha256 mismatch (tampered) for {tid}")
                    if (not lj_q.is_file() or lj_q.resolve() != lj_q
                            or lj_q.resolve() != fp_q.resolve()):
                        raise ValueError(f"queue sync argv output path changed or redirected for {tid}")
                    hobj_q = _load_json_object_strict(raw_q_bytes, f"queue sync harvest JSON for {tid}")
                    rw_q, _ = _extract_harvest_wall_seconds(hobj_q, tid)
                    if rw_q is not None and rw_q > 0.0:
                        wall_q_s = rw_q
                    cpu_rep_q_s = _extract_harvest_cpu_seconds(hobj_q, tid)
                else:
                    # Fileless failed harvest: require non-empty harvest_path inside repo with no redirected parent dirs or output file.
                    if os.path.lexists(lj_q):
                        raise ValueError(f"queue sync fileless failed task {tid} now has an output file")
                    hp_q = p.get("harvest_path")
                    if not isinstance(hp_q, str) or not hp_q.strip():
                        raise ValueError(f"queue sync fileless failed task {tid} missing harvest_path")
                    fp_q = Path(hp_q) if Path(hp_q).is_absolute() else (repo_res_q / hp_q)
                    lj_res_q = lj_q.resolve(strict=False)
                    fp_res_q = fp_q.resolve(strict=False)
                    if (lj_q != fp_q
                            or lj_res_q != lj_q or fp_res_q != fp_q
                            or not fp_res_q.is_relative_to(repo_res_q) or fp_res_q == repo_res_q):
                        raise ValueError(f"queue sync fileless failed task {tid} output path changed, redirected, or escapes repo")
                # Enforce current attempt_records duration floor (prevents post-settlement prior-attempt injection).
                rem_q_s = 0.0
                if str(t.get("node") or "") in ("colab-g1", "boden-4090d") and str(p.get("harvest_sha256") or "").strip():
                    _, rd_q = _read_g1_remote_duration(repo_res_q, tid, rk, str(p.get("harvest_sha256") or "").strip().lower())
                    if rd_q is not None and _is_finite_number(rd_q) and float(rd_q) > 0:
                        rem_q_s = float(rd_q)
                raw_att_q = t.get("attempts")
                cur_att_q = raw_att_q if type(raw_att_q) is int and raw_att_q > 0 else None
                hist_q = t.get("history") or []
                if not isinstance(hist_q, list):
                    raise ValueError(f"queue sync malformed history for {tid}")
                unbound_q = any(
                    (not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False)
                    for ev in hist_q
                )
                recs_q = t.get("attempt_records") or []
                if not isinstance(recs_q, list):
                    raise ValueError(f"queue sync malformed attempt_records for {tid}")
                pos_walls_q: list[float] = []
                nr_prior_q: list[float] = []
                for rr_idx, rr_q in enumerate(recs_q):
                    if not isinstance(rr_q, dict):
                        raise ValueError(f"queue sync malformed attempt_record for {tid}")
                    ws_q = rr_q.get("wall_s")
                    if _is_finite_number(ws_q) and float(ws_q) > 0:
                        wf_q = float(ws_q)
                        pos_walls_q.append(wf_q)
                        ra_q = rr_q.get("attempt")
                        is_fin_q = (
                            rr_idx == len(recs_q) - 1
                            and cur_att_q is not None
                            and type(ra_q) is int
                            and ra_q == cur_att_q
                        )
                        if not is_fin_q and not (rr_q.get("resumed") is True and not unbound_q):
                            nr_prior_q.append(wf_q)
                ver_q_s = max(wall_q_s, rem_q_s)
                min_billed_q_s = (ver_q_s + sum(nr_prior_q)) if ver_q_s > 0.0 else sum(pos_walls_q)
                if not skip_floor_checks:
                    if min_billed_q_s > 0.0 and float(p["actual_gpuh"]) + 1e-6 < max(1e-6, round(min_billed_q_s / 3600.0, 6)):
                        raise ValueError(
                            f"queue sync settled actual_gpuh={p['actual_gpuh']!r} under-bills current attempt_records floor for {tid}"
                        )
                    if min_billed_q_s > 0.0:
                        tp_cpu_q = p.get("cpu_seconds")
                        tp_csrc_q = str(p.get("cpu_seconds_source") or "").strip().lower()
                        if tp_csrc_q not in ("reported", "wall_clock_fallback"):
                            raise ValueError(
                                f"queue sync settled task {tid} has invalid or missing cpu_seconds_source={p.get('cpu_seconds_source')!r}"
                            )
                        if tp_csrc_q == "reported" and cpu_rep_q_s is None:
                            raise ValueError(
                                f"queue sync settled cpu_seconds_source='reported' without reported CPU for {tid}"
                            )
                        min_cpu_q_s = (
                            cpu_rep_q_s
                            if (tp_csrc_q == "reported" and cpu_rep_q_s is not None)
                            else max(cpu_rep_q_s or 0.0, min_billed_q_s)
                        )
                        if not _is_finite_number(tp_cpu_q) or float(tp_cpu_q) + 1e-3 < min_cpu_q_s:
                            raise ValueError(
                                f"queue sync settled cpu_seconds={tp_cpu_q!r} under-bills current CPU floor ({min_cpu_q_s}) for {tid}"
                            )
                prev_cost = t.get("actual_gpuh")
                if prev_cost is not None:
                    if not _is_finite_number(prev_cost):
                        raise ValueError(f"queue sync invalid actual_gpuh for {tid}: {prev_cost!r}")
                    if allow_cost_raise:
                        if float(prev_cost) <= 0 or float(prev_cost) > float(p["actual_gpuh"]):
                            raise ValueError(f"queue sync conflicting actual_gpuh for {tid}: {prev_cost!r} > {p['actual_gpuh']!r}")
                    elif float(prev_cost) != float(p["actual_gpuh"]):
                        raise ValueError(f"queue sync conflicting actual_gpuh for {tid}: {prev_cost!r} != {p['actual_gpuh']!r}")
                matched[tid] = t
            missing = sorted(set(by_tid_local) - set(matched))
            if missing:
                raise ValueError(f"queue sync missing reconciled task rows: {missing}")
            return matched

        def _validate_replay_state(
            st_obj: dict, row_obj: dict, *, allow_upgrade: bool = False
        ) -> tuple[dict, dict | None]:
            mid_r = row_obj.get("primary_mail")
            job_r = (st_obj.get("jobs") or {}).get(mid_r) if isinstance(mid_r, str) else None
            if not isinstance(job_r, dict) or job_r.get("status") != "done":
                raise ValueError(f"replay for {rk} requires completed primary job record")
            for pkey in ("pid", "worker_pid"):
                if job_r.get(pkey) is not None:
                    raise ValueError(f"replay for {rk} blocked: uncleared local {pkey}={job_r.get(pkey)!r}")
            proof_r = row_obj.get(proof_field)
            if not isinstance(proof_r, dict) or proof_r.get("request") != rk:
                raise ValueError(f"replay for {rk} missing valid {proof_field}")
            expected_mode = "science" if science else "infrastructure"
            is_pre142_legacy = (
                allow_upgrade
                and not science
                and "mode" not in proof_r
                and isinstance(proof_r.get("at"), (int, float))
                and not isinstance(proof_r.get("at"), bool)
                and not proof_r.get("legacy_alias_upgrades")
            )
            if proof_r.get("mode") != expected_mode and not is_pre142_legacy:
                if (not science and "mode" not in proof_r
                        and isinstance(proof_r.get("at"), (int, float))
                        and not isinstance(proof_r.get("at"), bool)):
                    raise ValueError(
                        f"replay for {rk} found pre-PR142 legacy harvest proof missing mode/cpu_seconds_source; "
                        "rerun with --upgrade-legacy-aliases to migrate and book monotonic cost deltas"
                    )
                raise ValueError(f"replay for {rk} has invalid {expected_mode} harvest proof mode")
            # P1-5: Revalidate promoted/attempt reply.json integrity on every replay (not only initial settlement).
            is_legacy_done_r = bool(proof_r.get("legacy_done_null_cost"))
            rep_info_r = _verify_harvest_reply_files(
                rk,
                row_obj,
                job_r,
                science=science,
                legacy_done_null_cost=is_legacy_done_r,
                require_attempt_id=is_legacy_done_r,
            )
            if is_legacy_done_r and not rep_info_r["saw_valid_reply_obj"]:
                raise ValueError(f"replay for {rk} legacy_done_null_cost missing valid promoted reply.json")
            if rep_info_r["null_cost_reply_override"] and proof_r.get("null_cost_reply_override") is not True:
                raise ValueError(f"replay for {rk} found reply.json without null_cost_reply_override proof")
            if proof_r.get("null_cost_reply_override") is True and not rep_info_r["null_cost_reply_override"]:
                raise ValueError(f"replay for {rk} claims null_cost_reply_override=True without valid reply.json override")
            if proof_r.get("verified_attempt_reply_sha256") != rep_info_r["verified_attempt_reply_sha"]:
                raise ValueError(f"replay for {rk} attempt reply.json sha256 mismatch")
            if proof_r.get("ignored_truncated_attempt_reply_sha256") != rep_info_r["ignored_truncated_attempt_sha"]:
                raise ValueError(f"replay for {rk} truncated attempt reply.json sha256 mismatch")
            p_tasks_r = proof_r.get("tasks")
            if not isinstance(p_tasks_r, list) or not p_tasks_r or not all(isinstance(p, dict) for p in p_tasks_r):
                raise ValueError(f"replay for {rk} has invalid harvest proof tasks")
            p_tids_r = [str(p.get("task_id") or "") for p in p_tasks_r]
            if not all(p_tids_r) or len(set(p_tids_r)) != len(p_tids_r) or proof_r.get("task_ids") != p_tids_r:
                raise ValueError(f"replay for {rk} has inconsistent or duplicate task_ids in harvest proof")
            known_rks_r = st_obj.get("by_request_key") if isinstance(st_obj.get("by_request_key"), dict) else {}
            q_by_tid = _validate_queue_rows(
                proof_r, known_rks=known_rks_r, skip_floor_checks=True
            )
            proof_gpuh = proof_r.get("actual_gpuh")
            proof_cpu = proof_r.get("cpu_seconds")
            row_gpuh = row_obj.get("actual_gpuh")
            if (not _is_finite_number(proof_gpuh) or float(proof_gpuh) <= 0
                    or not _is_finite_number(row_gpuh) or abs(float(row_gpuh) - float(proof_gpuh)) > 1e-6
                    or not _is_finite_number(proof_cpu) or float(proof_cpu) < 0):
                raise ValueError(f"replay for {rk} has invalid proof cost metadata")
            sum_tp_gpuh = 0.0
            sum_tp_cpu = 0.0
            sum_r7_min_cpu = 0.0
            sum_new_min_cpu = 0.0
            tp_statuses_r: set[str] = set()
            needs_alias_upgrade = bool(is_pre142_legacy)
            any_partial_artifacts_u = False
            partial_keys_u: set[str] = set()
            upgraded_tasks: list[dict] = []
            tasks_delta: list[dict] = []
            for tp_r in p_tasks_r:
                tid_r = str(tp_r.get("task_id") or "")
                qt_r = q_by_tid.get(tid_r)
                if not isinstance(qt_r, dict):
                    raise ValueError(f"replay for {rk} references missing queue task {tid_r}")
                if science:
                    if qt_r.get("status") != "done" or qt_r.get("reconcile_needed") is True:
                        raise ValueError(f"replay for {rk} science task {tid_r} is not done")
                    qt_att_r = qt_r.get("attempts")
                    qt_recs_r = qt_r.get("attempt_records")
                    if (type(qt_att_r) is not int or qt_att_r <= 0
                            or not isinstance(qt_recs_r, list) or not qt_recs_r
                            or not isinstance(qt_recs_r[-1], dict)
                            or type(qt_recs_r[-1].get("rc")) is not int or qt_recs_r[-1].get("rc") != 0
                            or type(qt_recs_r[-1].get("attempt")) is not int or qt_recs_r[-1].get("attempt") != qt_att_r):
                        raise ValueError(
                            f"replay for {rk} science task {tid_r} lacks clean terminal attempt_records[-1] rc==0"
                        )
                tp_ag = tp_r.get("actual_gpuh")
                tp_cpu = tp_r.get("cpu_seconds")
                if not _is_finite_number(tp_ag) or float(tp_ag) <= 0 or not _is_finite_number(tp_cpu) or float(tp_cpu) < 0:
                    raise ValueError(f"replay for {rk} task {tid_r} has invalid settled cost")
                sum_tp_gpuh += float(tp_ag)
                sum_tp_cpu += float(tp_cpu)
                tp_s = str(tp_r.get("harvest_status") or "").strip().lower()
                tp_statuses_r.add(tp_s)
                hsha_r = str(tp_r.get("harvest_sha256") or "").lower()
                q_sha_r = str(qt_r.get("result_sha256") or "").lower()
                wall_r: float | None = None
                cpu_rep_r: float | None = None
                r7_wall_r: float | None = None
                r7_cpu_rep_r: float | None = None
                tp_has_partial_crash = False
                tp_pkeys_r: list[str] = []
                if not science and qt_r.get("status") == "failed" and not q_sha_r and not hsha_r:
                    if tp_s not in HARVEST_INFRA_STATUSES:
                        raise ValueError(f"replay for {rk} task {tid_r} has invalid failed status {tp_s!r}")
                else:
                    hp_r = tp_r.get("harvest_path")
                    if not isinstance(hp_r, str) or not hp_r or not hsha_r or (q_sha_r and q_sha_r != hsha_r):
                        raise ValueError(f"replay for {rk} task {tid_r} missing valid harvest path/sha256")
                    fp_r = Path(hp_r) if Path(hp_r).is_absolute() else (repo_root / hp_r)
                    if (not fp_r.is_file() or fp_r.resolve() != fp_r
                            or not fp_r.resolve().is_relative_to(repo_root.resolve())):
                        raise ValueError(f"replay for {rk} task {tid_r} harvest file missing or redirected")
                    raw_r = fp_r.read_bytes()
                    if hashlib.sha256(raw_r).hexdigest() != hsha_r:
                        raise ValueError(f"replay for {rk} task {tid_r} harvest sha256 mismatch")
                    obj_r = _load_json_object_strict(raw_r, f"replay harvest JSON for {tid_r}")
                    if science:
                        obj_stat_r = str(obj_r.get("status") or "").strip().lower()
                        if obj_stat_r != tp_s:
                            raise ValueError(f"replay for {rk} task {tid_r} status mismatch ({obj_stat_r!r} != {tp_s!r})")
                        if "completed" in obj_r and obj_r["completed"] is not None and obj_r["completed"] is not True:
                            raise ValueError(f"replay for {rk} task {tid_r} contradicts completion")
                        if _find_science_failure_field(obj_r) is not None:
                            raise ValueError(f"replay for {rk} task {tid_r} contains failure field")
                        if not _is_valid_science_harvest_status(tp_s):
                            if (tp_r.get("harvest_status_source") != "science_payload_status"
                                    or not _is_valid_science_harvest_status(tp_s, has_science_payload=_has_substantive_science_payload(obj_r))):
                                raise ValueError(f"replay for {rk} task {tid_r} has invalid custom science status {tp_s!r}")
                    else:
                        if tp_s not in HARVEST_INFRA_STATUSES:
                            raise ValueError(f"replay for {rk} task {tid_r} has invalid infra status {tp_s!r}")
                        if obj_r.get("completed") is True or _has_nonempty_science_payload(obj_r):
                            raise ValueError(f"replay for {rk} task {tid_r} contains scientific payload")
                        pkeys_r = _find_partial_science_keys(obj_r)
                        obj_stat_r = str(obj_r.get("status") or "").strip().lower()
                        if obj_stat_r:
                            if obj_stat_r != tp_s:
                                raise ValueError(
                                    f"replay for {rk} task {tid_r} infra status mismatch ({obj_stat_r!r} != {tp_s!r})"
                                )
                        else:
                            stage_r = str(obj_r.get("stage") or "").strip().lower()
                            err_r = obj_r.get("error")
                            unk_r = [
                                k for k, v in obj_r.items()
                                if str(k) not in HARVEST_EARLY_ERROR_ENVELOPE_KEYS and not _is_empty_skeleton_value(v)
                            ]
                            if not (tp_s == "infrastructure"
                                    and tp_r.get("harvest_status_source") == "early_stage_error"
                                    and stage_r in HARVEST_INFRA_EARLY_STAGES
                                    and isinstance(err_r, str) and bool(err_r.strip())
                                    and not bool(obj_r.get("completed"))
                                    and not pkeys_r
                                    and _is_valid_early_error_envelope(obj_r)
                                    and not unk_r):
                                raise ValueError(
                                    f"replay for {rk} task {tid_r} empty status does not qualify as early_stage_error"
                                )
                        if pkeys_r:
                            if not _has_verified_crash_evidence(obj_r, tp_s):
                                raise ValueError(f"replay for {rk} task {tid_r} missing verified crash evidence for partial artifacts")
                            tp_has_partial_crash = True
                            tp_pkeys_r = sorted({str(k) for k in pkeys_r if str(k)})
                            if not is_pre142_legacy and (
                                tp_r.get("contains_partial_artifacts") is not True
                                or proof_r.get("contains_partial_artifacts") is not True
                            ):
                                raise ValueError(f"replay for {rk} task {tid_r} missing partial crash artifact markers")
                    wall_r, _ = _extract_harvest_wall_seconds(obj_r, tid_r)
                    cpu_rep_r = _extract_harvest_cpu_seconds(obj_r, tid_r)
                    r7_wall_r, r7_cpu_rep_r = _extract_r7_wall_and_cpu(obj_r, tid_r)
                node_r = str(qt_r.get("node") or "")
                rem_r = None
                if node_r in ("colab-g1", "boden-4090d") and hsha_r:
                    _, rem_r = _read_g1_remote_duration(repo_root, tid_r, rk, hsha_r)
                raw_att_r = qt_r.get("attempts")
                cur_att_r = raw_att_r if type(raw_att_r) is int and raw_att_r > 0 else None
                hist_r = qt_r.get("history") or []
                if not isinstance(hist_r, list):
                    raise ValueError(f"replay for {rk} task {tid_r} has malformed history")
                unbound_r = any((not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False) for ev in hist_r)
                recs_r = qt_r.get("attempt_records") or []
                if not isinstance(recs_r, list):
                    raise ValueError(f"replay for {rk} task {tid_r} has malformed attempt_records")
                rec_walls_r: list[float] = []
                nr_prior_r: list[float] = []
                for rr_idx_r, rr in enumerate(recs_r):
                    if not isinstance(rr, dict):
                        raise ValueError(f"replay for {rk} task {tid_r} has malformed attempt_record")
                    rw_r = rr.get("wall_s")
                    if not (_is_finite_number(rw_r) and float(rw_r) > 0):
                        continue
                    wf_r = float(rw_r)
                    rec_walls_r.append(wf_r)
                    ra_r = rr.get("attempt")
                    is_fin_r = (
                        rr_idx_r == len(recs_r) - 1
                        and cur_att_r is not None
                        and type(ra_r) is int
                        and ra_r == cur_att_r
                    )
                    if not is_fin_r and not (rr.get("resumed") is True and not unbound_r):
                        nr_prior_r.append(wf_r)

                cands_new_r = [v for v in (wall_r, rem_r) if v is not None and v > 0]
                if cands_new_r:
                    min_billed_new_r = max(cands_new_r) + sum(nr_prior_r)
                elif rec_walls_r:
                    min_billed_new_r = sum(rec_walls_r)
                else:
                    raise ValueError(f"replay for {rk} task {tid_r} cannot determine positive duration")
                min_gpuh_new_r = max(1e-6, round(min_billed_new_r / 3600.0, 6))
                tp_pre142_missing_csrc = is_pre142_legacy and ("cpu_seconds_source" not in tp_r)
                tp_csrc_r = str(tp_r.get("cpu_seconds_source") or "").strip().lower()
                if not tp_pre142_missing_csrc and tp_csrc_r not in ("reported", "wall_clock_fallback"):
                    raise ValueError(
                        f"replay for {rk} task {tid_r} has invalid or missing cpu_seconds_source={tp_r.get('cpu_seconds_source')!r}"
                    )
                if tp_csrc_r == "reported" and cpu_rep_r is None:
                    raise ValueError(f"replay for {rk} task {tid_r} claims cpu_seconds_source='reported' without reported CPU")
                if tp_pre142_missing_csrc:
                    min_cpu_new_r = cpu_rep_r if cpu_rep_r is not None else min_billed_new_r
                else:
                    min_cpu_new_r = (
                        cpu_rep_r
                        if (tp_csrc_r == "reported" and cpu_rep_r is not None)
                        else max(cpu_rep_r or 0.0, min_billed_new_r)
                    )

                cands_r7_r = [v for v in (r7_wall_r, rem_r) if v is not None and v > 0]
                if cands_r7_r:
                    min_billed_r7_r = max(cands_r7_r) + sum(nr_prior_r)
                elif rec_walls_r:
                    min_billed_r7_r = sum(rec_walls_r)
                else:
                    min_billed_r7_r = 0.0
                min_gpuh_r7_r = max(1e-6, round(min_billed_r7_r / 3600.0, 6)) if min_billed_r7_r > 0.0 else 0.0
                if tp_pre142_missing_csrc:
                    min_cpu_r7_r = r7_cpu_rep_r if r7_cpu_rep_r is not None else 0.0
                else:
                    min_cpu_r7_r = (
                        r7_cpu_rep_r
                        if (tp_csrc_r == "reported" and r7_cpu_rep_r is not None)
                        else max(r7_cpu_rep_r or 0.0, min_billed_r7_r)
                    )

                gpu_gap_alias = float(tp_ag) + 1e-6 < min_gpuh_new_r
                cpu_gap_alias = float(tp_cpu) + 1e-3 < min_cpu_new_r
                sum_r7_min_cpu += min_cpu_r7_r
                sum_new_min_cpu += min_cpu_new_r

                tp_copy = copy.deepcopy(tp_r)
                if isinstance(tp_copy.get("partial_artifact_keys"), list):
                    partial_keys_u.update(str(k) for k in tp_copy["partial_artifact_keys"] if str(k))
                if tp_has_partial_crash:
                    tp_copy["contains_partial_artifacts"] = True
                    if tp_pkeys_r:
                        existing_tp_pk = tp_copy.get("partial_artifact_keys")
                        merged_tp_pk = sorted(
                            (set(str(k) for k in existing_tp_pk if str(k)) if isinstance(existing_tp_pk, list) else set())
                            | set(tp_pkeys_r)
                        )
                        tp_copy["partial_artifact_keys"] = merged_tp_pk
                        partial_keys_u.update(merged_tp_pk)
                    any_partial_artifacts_u = True
                if tp_pre142_missing_csrc:
                    if min_gpuh_r7_r > 0.0 and float(tp_ag) + 1e-6 < min_gpuh_r7_r:
                        raise ValueError(
                            f"replay for {rk} task {tid_r} under-bills verified GPU cost ({tp_ag} < {min_gpuh_r7_r})"
                        )
                    if min_cpu_r7_r > 0.0 and float(tp_cpu) + 1e-3 < min_cpu_r7_r:
                        raise ValueError(
                            f"replay for {rk} task {tid_r} under-bills verified CPU cost ({tp_cpu} < {min_cpu_r7_r})"
                        )
                    tp_copy["cpu_seconds_source"] = "reported" if cpu_rep_r is not None else "wall_clock_fallback"
                if gpu_gap_alias or cpu_gap_alias:
                    # Only proofs that strictly satisfy legacy R7 floors may qualify for monotonic alias upgrade;
                    # tampered proofs below R7 floors are rejected unconditionally.
                    if min_gpuh_r7_r > 0.0 and float(tp_ag) + 1e-6 < min_gpuh_r7_r:
                        raise ValueError(
                            f"replay for {rk} task {tid_r} under-bills verified GPU cost ({tp_ag} < {min_gpuh_r7_r})"
                        )
                    if min_cpu_r7_r > 0.0 and float(tp_cpu) + 1e-3 < min_cpu_r7_r:
                        raise ValueError(
                            f"replay for {rk} task {tid_r} under-bills verified CPU cost ({tp_cpu} < {min_cpu_r7_r})"
                        )
                    if not allow_upgrade:
                        if gpu_gap_alias:
                            raise ValueError(
                                f"replay for {rk} task {tid_r} under-bills current alias GPU cost "
                                f"({tp_ag} < {min_gpuh_new_r}); rerun with --upgrade-legacy-aliases to book the monotonic delta"
                            )
                        raise ValueError(
                            f"replay for {rk} task {tid_r} under-bills current alias CPU cost "
                            f"({tp_cpu} < {min_cpu_new_r}); rerun with --upgrade-legacy-aliases to book the monotonic delta"
                        )
                    needs_alias_upgrade = True
                    new_tp_ag = max(float(tp_ag), min_gpuh_new_r)
                    new_tp_cpu = round(max(float(tp_cpu), min_cpu_new_r), 6)
                    new_tp_billed = round(max(float(tp_r.get("billed_seconds") or 0.0), min_billed_new_r), 3)
                    tp_copy["actual_gpuh"] = round(new_tp_ag, 6)
                    tp_copy["cpu_seconds"] = new_tp_cpu
                    tp_copy["billed_seconds"] = new_tp_billed
                    if wall_r is not None and (tp_r.get("wall_seconds") is None or float(tp_r.get("wall_seconds") or 0.0) < wall_r):
                        tp_copy["wall_seconds"] = wall_r
                    if tp_pre142_missing_csrc:
                        tp_copy["cpu_seconds_source"] = "reported" if cpu_rep_r is not None else "wall_clock_fallback"
                    elif cpu_rep_r is not None and cpu_rep_r + 1e-3 >= min_billed_new_r and new_tp_cpu >= cpu_rep_r - 1e-6:
                        tp_copy["cpu_seconds_source"] = "reported"
                    tasks_delta.append({
                        "task_id": tid_r,
                        "previous_actual_gpuh": round(float(tp_ag), 6),
                        "new_actual_gpuh": tp_copy["actual_gpuh"],
                        "delta_gpuh": round(tp_copy["actual_gpuh"] - float(tp_ag), 6),
                        "previous_cpu_seconds": round(float(tp_cpu), 6),
                        "new_cpu_seconds": new_tp_cpu,
                        "delta_cpu_seconds": round(new_tp_cpu - float(tp_cpu), 6),
                    })
                upgraded_tasks.append(tp_copy)

            if float(proof_gpuh) + 1e-6 < round(sum_tp_gpuh, 6):
                raise ValueError(f"replay for {rk} aggregate actual_gpuh ({proof_gpuh}) < task sum ({sum_tp_gpuh})")
            if float(proof_cpu) + 1e-3 < round(sum_tp_cpu, 6):
                raise ValueError(f"replay for {rk} aggregate cpu_seconds ({proof_cpu}) < task sum ({sum_tp_cpu})")
            if rep_info_r["reply_reported_gpu_h"] > float(proof_gpuh) + 1e-6:
                raise ValueError(f"replay for {rk} aggregate actual_gpuh ({proof_gpuh}) under-bills reply.json gpuh ({rep_info_r['reply_reported_gpu_h']})")
            if rep_info_r["reply_reported_cpu_s"] > float(proof_cpu) + 1e-3:
                raise ValueError(f"replay for {rk} aggregate cpu_seconds ({proof_cpu}) under-bills reply.json cpu_seconds ({rep_info_r['reply_reported_cpu_s']})")
            default_agg_r = "completed" if science else "infrastructure"
            expected_agg_r = next(iter(tp_statuses_r)) if len(tp_statuses_r) == 1 else default_agg_r
            if str(proof_r.get("harvest_status") or "").strip().lower() != expected_agg_r:
                raise ValueError(f"replay for {rk} aggregate harvest_status mismatch")

            agg_new_gpuh = max(float(proof_gpuh), round(sum(float(p["actual_gpuh"]) for p in upgraded_tasks), 6))
            agg_new_cpu = round(max(float(proof_cpu), sum_new_min_cpu, sum(float(p["cpu_seconds"]) for p in upgraded_tasks)), 6)
            if not needs_alias_upgrade and (float(proof_cpu) + 1e-3 < sum_new_min_cpu or float(proof_gpuh) + 1e-6 < agg_new_gpuh):
                if float(proof_cpu) + 1e-3 < sum_r7_min_cpu:
                    raise ValueError(f"replay for {rk} aggregate cpu_seconds ({proof_cpu}) < verified minimum ({sum_r7_min_cpu})")
                if not allow_upgrade:
                    raise ValueError(
                        f"replay for {rk} aggregate cost under-bills current alias floor "
                        f"(gpu={proof_gpuh}/{agg_new_gpuh}, cpu={proof_cpu}/{agg_new_cpu}); "
                        "rerun with --upgrade-legacy-aliases to book the monotonic delta"
                    )
                needs_alias_upgrade = True

            if not needs_alias_upgrade:
                # Strict post-check against full PR #143 floors on queue rows
                _validate_queue_rows(proof_r, known_rks=known_rks_r, skip_floor_checks=False)
                return proof_r, None

            if float(proof_cpu) + 1e-3 < sum_r7_min_cpu:
                raise ValueError(f"replay for {rk} aggregate cpu_seconds ({proof_cpu}) < verified minimum ({sum_r7_min_cpu})")

            upgraded_proof = copy.deepcopy(proof_r)
            if is_pre142_legacy:
                upgraded_proof["mode"] = expected_mode
                upgraded_proof["legacy_pre142_at"] = proof_r["at"]
                upgraded_proof["at"] = _now()
            if any_partial_artifacts_u:
                upgraded_proof["contains_partial_artifacts"] = True
                existing_top_pk = upgraded_proof.get("partial_artifact_keys")
                merged_top_pk = sorted(
                    (set(str(k) for k in existing_top_pk if str(k)) if isinstance(existing_top_pk, list) else set())
                    | partial_keys_u
                )
                if merged_top_pk:
                    upgraded_proof["partial_artifact_keys"] = merged_top_pk
            upgraded_proof["tasks"] = upgraded_tasks
            upgraded_proof["actual_gpuh"] = round(agg_new_gpuh, 6)
            upgraded_proof["cpu_seconds"] = agg_new_cpu
            upgraded_proof["billed_seconds"] = round(
                max(float(proof_r.get("billed_seconds") or 0.0), sum(float(p.get("billed_seconds") or 0.0) for p in upgraded_tasks)),
                3,
            )
            cpu_srcs_u = {str(p.get("cpu_seconds_source") or "") for p in upgraded_tasks if p.get("cpu_seconds_source")}
            if cpu_srcs_u:
                upgraded_proof["cpu_seconds_source"] = next(iter(cpu_srcs_u)) if len(cpu_srcs_u) == 1 else "mixed"
            delta_gpuh = round(upgraded_proof["actual_gpuh"] - float(proof_gpuh), 6)
            delta_cpu = round(upgraded_proof["cpu_seconds"] - float(proof_cpu), 6)
            upgrade_entry = {
                "previous_actual_gpuh": round(float(proof_gpuh), 6),
                "previous_cpu_seconds": round(float(proof_cpu), 6),
                "new_actual_gpuh": upgraded_proof["actual_gpuh"],
                "new_cpu_seconds": upgraded_proof["cpu_seconds"],
                "delta_gpuh": delta_gpuh,
                "delta_cpu_seconds": delta_cpu,
                "tasks_delta": tasks_delta,
                "note": note.strip(),
                "at": _now(),
            }
            if is_pre142_legacy:
                upgrade_entry["legacy_pre142_schema_migration"] = True
            upgrades_hist = list(upgraded_proof.get("legacy_alias_upgrades") or [])
            upgrades_hist.append(upgrade_entry)
            upgraded_proof["legacy_alias_upgrades"] = upgrades_hist
            _validate_queue_rows(
                upgraded_proof,
                known_rks=known_rks_r,
                skip_floor_checks=False,
                allow_cost_raise_override=True,
            )
            return upgraded_proof, upgrade_entry

        # Validate state & queue rows BEFORE mutating Bridge state so a failing check never leaves split-brain state.
        st_pre = _state()
        known_rks_pre = st_pre.get("by_request_key") if isinstance(st_pre.get("by_request_key"), dict) else {}
        existing_pre = known_rks_pre.get(rk)
        if isinstance(existing_pre, dict) and isinstance(existing_pre.get(other_field), dict):
            raise ValueError(f"request {rk} already settled under conflicting field {other_field}")
        is_existing_replay = (
            isinstance(existing_pre, dict)
            and existing_pre.get("status") == "done"
            and isinstance(existing_pre.get(proof_field), dict)
            and existing_pre[proof_field].get("request") == rk
        )
        if not apply:
            if is_existing_replay:
                target_proof, upgrade_info = _validate_replay_state(
                    st_pre, existing_pre, allow_upgrade=upgrade_legacy_aliases
                )
                out_dry: dict = {
                    "applied": False,
                    "science": science,
                    "idempotent_queue_sync": True,
                    "upgraded_legacy_aliases": bool(upgrade_info),
                    "proof": target_proof,
                }
                if upgrade_info:
                    out_dry["delta_gpuh"] = upgrade_info["delta_gpuh"]
                    out_dry["delta_cpu_seconds"] = upgrade_info["delta_cpu_seconds"]
                return out_dry
            _, _, pre_proof = _verify_harvest_actual_cost_candidate(st_pre, rk, repo_root, qdata, science=science)
            _validate_queue_rows(pre_proof, known_rks=known_rks_pre)
            return {"applied": False, "science": science, "proof": pre_proof}

        if is_existing_replay:
            replay_proof, replay_upgrade = _validate_replay_state(
                st_pre, existing_pre, allow_upgrade=upgrade_legacy_aliases
            )
            _validate_queue_rows(
                replay_proof,
                known_rks=known_rks_pre,
                allow_cost_raise_override=bool(replay_upgrade),
            )
        else:
            _, _, pre_proof = _verify_harvest_actual_cost_candidate(st_pre, rk, repo_root, qdata, science=science)
            _validate_queue_rows(pre_proof, known_rks=known_rks_pre)

        # Support idempotent queue-row completion (and explicit monotonic legacy-alias delta upgrade) if Bridge already settled.
        def _apply_bridge(st: dict) -> tuple[dict, bool, dict | None]:
            existing_row = (st.get("by_request_key") or {}).get(rk)
            if isinstance(existing_row, dict) and isinstance(existing_row.get(other_field), dict):
                raise ValueError(f"request {rk} already settled under conflicting field {other_field}")
            if (isinstance(existing_row, dict)
                    and existing_row.get("status") == "done"
                    and isinstance(existing_row.get(proof_field), dict)
                    and existing_row[proof_field].get("request") == rk):
                r_proof, r_upgrade = _validate_replay_state(
                    st, existing_row, allow_upgrade=upgrade_legacy_aliases
                )
                if r_upgrade is not None:
                    mid_u = existing_row.get("primary_mail")
                    job_u = (st.get("jobs") or {}).get(mid_u) if isinstance(mid_u, str) else None
                    if not isinstance(job_u, dict):
                        raise ValueError(f"legacy alias upgrade for {rk} missing primary job record")
                    up_tag = (
                        f"legacy-alias-upgrade +gpu={r_upgrade['delta_gpuh']:.6f} "
                        f"+cpu={r_upgrade['delta_cpu_seconds']:.3f}s"
                    )
                    if note.strip():
                        up_tag = f"{up_tag}: {note.strip()}"
                    existing_row["actual_gpuh"] = r_proof["actual_gpuh"]
                    existing_row[proof_field] = r_proof
                    old_rn = str(existing_row.get("note") or "")
                    if up_tag not in old_rn:
                        existing_row["note"] = f"{up_tag} | {old_rn}".strip(" |")
                    job_u["actual_gpuh"] = r_proof["actual_gpuh"]
                    job_u[proof_field] = r_proof
                    old_jn = str(job_u.get("note") or "")
                    if up_tag not in old_jn:
                        job_u["note"] = f"{up_tag} | {old_jn}".strip(" |")
                return r_proof, True, r_upgrade
            row, job, proof = _verify_harvest_actual_cost_candidate(st, rk, repo_root, qdata, science=science)
            gpuh = proof["actual_gpuh"]
            prefix = "science-harvest-reconciled" if science else "harvest-reconciled"
            tag = f"{prefix} actual_gpuh={gpuh:.6f} ({proof['harvest_status']}, tasks={','.join(proof['task_ids'])})"
            if note.strip():
                tag = f"{tag}: {note.strip()}"
            row["status"] = "done"
            row["actual_gpuh"] = gpuh
            row[proof_field] = proof
            row["ended"] = row.get("ended") or _now()
            old_note = str(row.get("note") or "")
            if tag not in old_note:
                row["note"] = f"{tag} | {old_note}".strip(" |")
            job["status"] = "done"
            job["actual_gpuh"] = gpuh
            job[proof_field] = proof
            job["ended"] = job.get("ended") or _now()
            jnote = str(job.get("note") or "")
            if tag not in jnote:
                job["note"] = f"{tag} | {jnote}".strip(" |")
            return proof, False, None

        proof, already_settled, applied_upgrade = _mutate(_apply_bridge)

        # Re-verify identity, terminal state, SHA-256, and actual_gpuh inside the SAME gpu_tasks.lock before writing QUEUE_DIR/gpu_tasks.json.
        by_tid = {p["task_id"]: p for p in proof["tasks"]}
        st_post = _state()
        known_rks_post = st_post.get("by_request_key") if isinstance(st_post.get("by_request_key"), dict) else {}
        matched_rows = _validate_queue_rows(
            proof,
            known_rks=known_rks_post,
            allow_cost_raise_override=bool(applied_upgrade),
        )
        for tid, t in matched_rows.items():
            t["actual_gpuh"] = by_tid[tid]["actual_gpuh"]
            t[queue_flag] = True
        _atomic(store_p, qdata)
    res_out: dict = {
        "applied": True,
        "science": science,
        "idempotent_queue_sync": already_settled,
        "upgraded_legacy_aliases": bool(applied_upgrade),
        "proof": proof,
    }
    if applied_upgrade:
        res_out["delta_gpuh"] = applied_upgrade["delta_gpuh"]
        res_out["delta_cpu_seconds"] = applied_upgrade["delta_cpu_seconds"]
    return res_out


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


def _process_stamp(pid):
    """Read a birth identity for the process, which stays distinct across PID reuse."""
    if type(pid) is not int or pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        api.OpenProcess.restype = wintypes.HANDLE
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        timestamps = [wintypes.FILETIME() for _ in range(4)]
        api.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            if api.GetProcessTimes(handle, *(ctypes.byref(value) for value in timestamps)):
                birth = timestamps[0]
                return (birth.dwHighDateTime << 32) | birth.dwLowDateTime
        finally:
            api.CloseHandle(handle)
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _machine_boot():
    """Return the kernel boot identity, plus Windows legacy process timing evidence."""
    if os.name != "nt":
        try:
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            return {"id": str(uuid.UUID(boot_id))}
        except (OSError, ValueError):
            return {}
    import ctypes as c

    class BootEnvironment(c.Structure):
        _fields_ = [("guid", c.c_ubyte * 16), ("firmware", c.c_uint), ("flags", c.c_ulonglong)]

    try:
        query = c.WinDLL("ntdll").NtQuerySystemInformation
        query.argtypes = (c.c_int, c.c_void_p, c.c_ulong, c.c_void_p)
        query.restype = c.c_long
        boot = BootEnvironment()
        times = (c.c_longlong * 6)()
        identity = {}
        if query(90, c.byref(boot), c.sizeof(boot), None) == 0 and any(boot.guid):
            identity["id"] = str(uuid.UUID(bytes_le=bytes(boot.guid)))
        if query(3, c.byref(times), c.sizeof(times), None) == 0 and 0 < times[0] < times[1]:
            ticks = c.WinDLL("kernel32").GetTickCount64
            ticks.argtypes = ()
            ticks.restype = c.c_ulonglong
            identity.update(filetime=times[0], uptime_ms=ticks())
        return identity
    except (AttributeError, OSError, ValueError):
        return {}


def _interrupted_by_boot(job, boot):
    previous = job.get("worker_boot") or job.get("reserved_boot") or {}
    if previous.get("id") and boot.get("id"):
        return previous["id"] != boot["id"]
    born = job.get("worker_stamp") or job.get("pid_stamp")
    # Older Windows workers have a kernel process FILETIME and no persisted boot GUID.
    # When the current BootTime is later, require an original start timestamp as corroboration.
    if os.name != "nt" or type(born) is not int or type(boot.get("filetime")) is not int:
        return False
    started = job.get("started")
    if type(started) not in (int, float) or born < 116444736000000000:
        return False
    if not born < boot["filetime"] or not started < boot["filetime"] / 10_000_000 - 11_644_473_600:
        return False
    if previous.get("filetime") == boot["filetime"]:
        return False
    return not previous or (type(previous.get("uptime_ms")) is int
                            and type(boot.get("uptime_ms")) is int
                            and boot["uptime_ms"] < previous["uptime_ms"])


def _runner_alive(job):
    if job.get("worker_claim_required") and not job.get("worker_pid"):
        return False
    pid = job.get("worker_pid") or job.get("pid")
    if not _pid_alive(pid):
        return False
    actual = _process_stamp(pid)
    expected = job.get("worker_stamp") if job.get("worker_pid") else job.get("pid_stamp")
    if expected is not None and actual is not None:
        return expected == actual
    if os.name == "nt" and actual is not None and job.get("started"):
        # Historical jobs had only a PID. A replacement process created well after
        # the launch window cannot be the original worker.
        born_at = actual / 10_000_000 - 11_644_473_600
        return born_at <= job["started"] + 60
    return True


# ---------------------------------------------------------------- request parsing & contract (P0-08)

def _strip_inline_comment(val: str) -> str:
    """Strip trailing inline comment ONLY when preceded by whitespace and outside quotes/paths with #L.. locators."""
    # Preserve locators like path/file.py#L12 or results.json#key.sub
    s = val.strip()
    if s.startswith("[") and s.endswith("]"):
        return s
    m = re.search(r"\s+#\s+.*$", s)
    if m:
        prefix = s[:m.start()].rstrip()
        if prefix:
            return prefix
    return s


def _parse_list_value(raw: str) -> list[str]:
    s = raw.strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except ValueError:
            pass
        return [x.strip().strip("'\"") for x in inner.split(",") if x.strip().strip("'\"")]
    return [s]


def parse_request(path: Path) -> dict:
    """Structured front-matter parser preserving `#` locators in paths and supporting JSON/list values."""
    text = path.read_text(encoding="utf-8-sig")
    meta: dict = {}
    m = re.match(r"\s*---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)", text, re.S)
    if m:
        lines = m.group(1).splitlines()
        cur_list_key: str | None = None
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if cur_list_key and re.match(r"^\s*-\s+", line):
                item = re.sub(r"^\s*-\s+", "", line).strip().strip("'\"")
                if isinstance(meta.get(cur_list_key), list):
                    meta[cur_list_key].append(item)
                continue
            cur_list_key = None
            k, sep, v = line.partition(":")
            if not sep:
                continue
            key = k.strip()
            val_clean = _strip_inline_comment(v)
            if val_clean == "":
                meta[key] = []
                cur_list_key = key
            elif val_clean.startswith("[") and val_clean.endswith("]"):
                meta[key] = _parse_list_value(val_clean)
            elif val_clean.lower() in ("true", "false"):
                meta[key] = (val_clean.lower() == "true")
            else:
                meta[key] = val_clean.strip("'\"")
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


def _split_locator(raw: str) -> tuple[str, str]:
    """Split 'path/to/file.json#L12' into ('path/to/file.json', 'L12') preserving locator."""
    if "#" in raw:
        p, loc = raw.split("#", 1)
        return p.strip(), loc.strip()
    return raw.strip(), ""


def _safe_under_roots(raw_path: str, roots: list[Path]) -> tuple[bool, Path | None, str]:
    base_str, _ = _split_locator(raw_path)
    if not base_str:
        return False, None, "empty path"
    p = Path(base_str)
    if ".." in p.parts:
        return False, None, f"path traversal rejected: {raw_path}"
    resolved = p.resolve() if p.is_absolute() else (roots[0] / p).resolve()
    for r in roots:
        try:
            if resolved.is_relative_to(r.resolve()):
                return True, resolved, ""
        except ValueError:
            continue
    return False, resolved, f"path outside allowed workspace roots: {raw_path}"


def compute_evidence_digest(meta: dict, body: str, req_path: Path, repo_root: Path) -> str:
    """Compute immutable digest binding request content + referenced evidence files."""
    if meta.get("evidence_digest"):
        return str(meta["evidence_digest"]).strip()
    h = hashlib.sha256()
    h.update(str(meta.get("id", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(meta.get("kind", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(meta.get("topic", "")).encode("utf-8"))
    h.update(b"\x00")
    if "execution_route" in meta:
        h.update(f"execution_route={meta['execution_route']}".encode("utf-8"))
        h.update(b"\x00")
    if "planning_route" in meta:
        h.update(f"planning_route={meta['planning_route']}".encode("utf-8"))
        h.update(b"\x00")
    h.update(body.strip().encode("utf-8"))
    ev_list = meta.get("evidence") or []
    if isinstance(ev_list, str):
        ev_list = _parse_list_value(ev_list)
    for item in sorted(ev_list):
        base_str, loc = _split_locator(str(item))
        p = Path(base_str)
        full = p if p.is_absolute() else (repo_root / p)
        h.update(b"\x00")
        h.update(f"{base_str}#{loc}".encode("utf-8"))
        if full.is_file():
            try:
                h.update(hashlib.sha256(full.read_bytes()).hexdigest().encode("ascii"))
            except OSError as exc:
                h.update(f"unreadable:{type(exc).__name__}".encode("ascii"))
    return h.hexdigest()


def _parse_due(due_str: str) -> float | None:
    s = str(due_str or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = _dt.datetime.strptime(s, fmt)
            if fmt.endswith("Z"):
                return dt.replace(tzinfo=_dt.timezone.utc).timestamp()
            return time.mktime(dt.timetuple())
        except ValueError:
            continue
    try:
        return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _topic_slug(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")


def _registered_topic_exp_dirs(topic: str, repo_root: Path) -> set[str]:
    """Return exact experiment directory names registered for `topic` in docs/ideas/master_idea_ledger.json."""
    topic_low = str(topic or "").strip().lower()
    if not topic_low:
        return set()
    ledger_p = repo_root / "docs" / "ideas" / "master_idea_ledger.json"
    if not ledger_p.is_file():
        return set()
    try:
        raw = json.loads(ledger_p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return set()
    rows = raw if isinstance(raw, list) else (raw.get("ideas") if isinstance(raw, dict) else [])
    if not isinstance(rows, list):
        return set()
    dirs: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("id") or "").strip().lower() != topic_low:
            continue
        cands: list[str] = []
        arts = row.get("artifacts")
        if isinstance(arts, list):
            cands.extend(str(a) for a in arts if a)
        elif isinstance(arts, str) and arts:
            cands.append(arts)
        for key in ("dir", "experiment_dir", "path"):
            v = row.get(key)
            if isinstance(v, str) and v.strip():
                cands.append(v.strip())
        for c in cands:
            norm = c.replace("\\", "/").strip().lower()
            m = re.search(r"(?:^|/)experiments/([^/]+)", norm)
            if m and m.group(1) and m.group(1) != "common":
                dirs.add(m.group(1))
    return dirs


def _exp_dir_matches_topic(exp_dir: str, topic: str, registered_dirs: set[str]) -> bool:
    """Match an `experiments/<exp_dir>` name against `topic`.

    - If `topic` is registered in the ledger with experiment dir(s), require exact membership.
    - Otherwise fall back to token-boundary slug match so `NV302-01` cannot match `nv302_010`.
    """
    exp_low = str(exp_dir or "").strip().lower()
    if not exp_low:
        return False
    if registered_dirs:
        return exp_low in registered_dirs
    tslug = _topic_slug(topic)
    if not tslug:
        return True
    return bool(re.search(rf"(?:^|_){re.escape(tslug)}(?:$|_)", exp_low))


def validate_contract(req_path: Path, parsed: dict, msg: dict, cfg: dict, state: dict, *, local=False) -> tuple[bool, list[str], dict]:
    """P0-08: strict executable permission contract check for all 4 GPT delegation kinds."""
    meta = parsed["meta"]
    body = parsed["body"]
    errors: list[str] = []

    rid = str(meta.get("id") or "").strip()
    kind = str(meta.get("kind") or "").strip()
    topic = str(meta.get("topic") or "").strip()
    sender_meta = str(meta.get("from") or "").strip()
    sender_mail = str(msg.get("from") or "").strip()

    if not rid:
        errors.append("missing required meta.id")
    if kind not in KINDS:
        errors.append(f"invalid kind={kind!r}; expected one of {KINDS}")
    if not topic:
        errors.append("missing required meta.topic")
    if bool(meta.get("local_handoff")) != local:
        errors.append("request must be delivered through its registered local or mailbox path")
    if not sender_meta:
        errors.append("missing required meta.from")
    elif sender_mail and sender_meta != sender_mail and sender_mail not in ("upgrade", "monitor", "idea-manager"):
        # Allow auditor/controller peer handoff; for registered sub-managers, allow ONLY their own owned lanes.
        is_review_pair = sender_meta in ("auditor", "controller") and sender_mail in ("auditor", "controller")
        is_sub_mgr = sender_mail in ar_mail.manager_names(QUEUE_DIR)
        if not is_review_pair:
            if is_sub_mgr:
                try:
                    owners = ar_mail.lane_owners(QUEUE_DIR)
                except Exception:
                    owners = {}
                if owners.get(sender_meta) != sender_mail:
                    errors.append(
                        f"sub-manager {sender_mail!r} is not the owner of lane {sender_meta!r} "
                        f"(owner={owners.get(sender_meta) or 'none'})"
                    )
            else:
                errors.append(f"sender identity mismatch: mail.from={sender_mail!r} != meta.from={sender_meta!r}")

    # Budget parsing
    raw_budget = meta.get("budget_gpuh", 0)
    try:
        budget = float(raw_budget)
        if budget < 0 or budget != budget:
            raise ValueError
    except (TypeError, ValueError):
        budget = -1.0
        errors.append(f"invalid budget_gpuh={raw_budget!r}")

    # Due deadline check
    if meta.get("due"):
        due_ts = _parse_due(str(meta["due"]))
        if due_ts is None:
            errors.append(f"unparseable due={meta['due']!r}")
        elif _now() > due_ts:
            errors.append(f"request expired: due={meta['due']}")

    # Allowed workspace roots
    repo_root = Path(cfg["repo"]).resolve()
    work_root = Path(cfg["workdir"]).resolve()
    allowed_roots = [repo_root, work_root, req_path.parent.resolve()]

    # Path containment & cross-topic isolation for evidence / allowed_dirs
    ev_list = meta.get("evidence") or []
    if isinstance(ev_list, str):
        ev_list = _parse_list_value(ev_list)
    req_ev_exist = bool(cfg.get("require_evidence_files_exist", True))
    for ev_item in ev_list:
        ok_p, resolved_ev, err_p = _safe_under_roots(str(ev_item), allowed_roots)
        if not ok_p:
            errors.append(err_p)
        elif req_ev_exist and resolved_ev is not None:
            if not resolved_ev.is_file():
                errors.append(f"evidence file missing: {ev_item}")
            elif resolved_ev.stat().st_size == 0:
                errors.append(f"evidence file empty: {ev_item}")
            else:
                try:
                    with open(resolved_ev, "rb") as _evf:
                        _evf.read(1)
                except OSError as exc:
                    errors.append(f"evidence file unreadable ({ev_item}): {exc}")
                else:
                    if resolved_ev.suffix.lower() == ".json":
                        try:
                            json.loads(resolved_ev.read_text(encoding="utf-8-sig"))
                        except (OSError, ValueError) as exc:
                            errors.append(f"evidence JSON invalid ({ev_item}): {exc}")

    allowed_dirs = meta.get("allowed_dirs") or []
    if isinstance(allowed_dirs, str):
        allowed_dirs = _parse_list_value(allowed_dirs)
    reg_exp_dirs = _registered_topic_exp_dirs(topic, repo_root)
    for ad in allowed_dirs:
        ok_p, resolved, err_p = _safe_under_roots(str(ad), allowed_roots)
        if not ok_p:
            errors.append(err_p)
        elif resolved is not None:
            # Block cross-topic experiment writes
            rel_low = str(resolved).replace("\\", "/").lower()
            m_exp = re.search(r"/experiments/([^/]+)", rel_low)
            if m_exp and not rel_low.endswith("/common") and not _exp_dir_matches_topic(m_exp.group(1), topic, reg_exp_dirs):
                errors.append(f"cross-topic path forbidden for topic={topic}: {ad}")

    # Check request directory itself is not cross-topic
    req_low = str(req_path.resolve()).replace("\\", "/").lower()
    m_req_exp = re.search(r"/experiments/([^/]+)", req_low)
    if m_req_exp and not _exp_dir_matches_topic(m_req_exp.group(1), topic, reg_exp_dirs):
        errors.append(f"request path belongs to another topic dir ({m_req_exp.group(1)} vs {topic})")

    # Kind-specific permission contract enforcement
    allow_gpu = bool(meta.get("allow_gpu", budget > 0))
    allow_write = bool(meta.get("allow_write", kind in ("validate", "branch_run")))
    lower_body = (body + "\n" + json.dumps(meta, ensure_ascii=False)).lower()
    lower_body_route = (_strip_background_blocks(body) + "\n" + json.dumps(meta, ensure_ascii=False)).lower()

    if kind in READONLY_KINDS:
        if budget > 0 or meta.get("allow_gpu") is True:
            errors.append(f"{kind} is read-only and must have budget_gpuh=0 (got {budget})")
        if meta.get("allow_write") is True:
            errors.append(f"{kind} is read-only; workspace write not allowed")
        if kind == "cross_check":
            # Prevent submitter self-review if reviewer matches author/executor
            if meta.get("executor") and str(meta["executor"]).strip() == sender_meta:
                errors.append("cross_check forbids executor self-review")
        elif kind == "analyze":
            # Token-guard (2026-12-21): cap repeated early Stage-0a analyze calls per topic
            cap = int(cfg.get("stage0a_analyze_cap_per_topic", 1) or 0)
            topic_up = topic.upper()
            is_test_topic = topic_up.startswith(("PING", "BRIDGE-VERIFY", "TEST"))
            subj_low = str(msg.get("subject") or "").lower()
            is_early_s0a = (
                any(tok in (subj_low + " " + lower_body_route[:800]) for tok in ("stage-0a", "stage0a", "stage 0a"))
                and not any(tok in (subj_low + " " + lower_body_route[:800]) for tok in ("stage-0b", "stage0b", "tier-1", "tier1", "tier-2", "tier2", "explosive_gain"))
            )
            if cap > 0 and is_early_s0a and not is_test_topic and not local and meta.get("override_analyze_cap") is not True:
                prev_cnt = sum(
                    1
                    for rk, rec in (state.get("by_request_key") or {}).items()
                    if rk != rid
                    and str(rec.get("topic") or "").strip().lower() == topic.lower()
                    and rec.get("kind") == "analyze"
                    and rec.get("status") not in ("rejected",)
                )
                if prev_cnt >= cap:
                    errors.append(
                        f"stage0a analyze cap reached for topic={topic} (prev={prev_cnt}>={cap}); "
                        "finish local preflight/Stage-0b first or set override_analyze_cap: true with manager approval"
                    )
    elif kind == "validate":
        if allow_gpu and budget <= 0:
            errors.append("validate with GPU execution requires budget_gpuh > 0 (zero-budget GPU request blocked)")
        if not allow_write and (allow_gpu or budget > 0):
            errors.append("validate with allow_write=false forbids GPU dispatch / budget_gpuh > 0")
        stage = str(meta.get("stage") or "").strip().lower()
        if stage not in ("probe", "confirm"):
            errors.append(f"validate requires explicit stage='probe'|'confirm' (got {stage!r})")
        if stage == "confirm":
            ok_pass, pass_err = _verify_auditor_pass_proof(
                topic=topic, meta=meta, sender_meta=sender_meta, sender_mail=sender_mail,
                allowed_roots=allowed_roots + [QUEUE_DIR.resolve()],
            )
            if not ok_pass:
                errors.append(pass_err)
        # Forbid holdout/seed modification unless explicitly authorized in allowed plan
        allowed_str = " ".join(str(x).lower() for x in (meta.get("allowed") or []))
        if any(tok in lower_body for tok in ("change_holdout", "modify_holdout", "change_seeds", "改留出", "改种子")):
            if "seed_override_authorized" not in allowed_str and meta.get("seed_override_authorized") is not True:
                errors.append("validate forbids modifying holdout split or seeds without explicit authorization")
    elif kind == "branch_run":
        iso_dir = str(meta.get("isolated_workdir") or meta.get("branch") or "").strip()
        if not iso_dir:
            errors.append("branch_run requires isolated_workdir or branch (e.g. gpt/<topic>-<short>)")
        else:
            ok_iso, _, iso_err = _safe_isolated_workdir(repo_root, iso_dir, require_nested=bool(local and allow_write))
            if not ok_iso:
                errors.append(f"branch_run invalid branch/workdir: {iso_err}")
        if allow_gpu and budget <= 0:
            errors.append("branch_run with allow_gpu=true requires budget_gpuh > 0")
        if budget > 0 and meta.get("allow_gpu") is False:
            errors.append("branch_run has budget_gpuh > 0 while allow_gpu=false (separate code-write vs GPU auth)")
        if not allow_write and (allow_gpu or budget > 0):
            errors.append("branch_run with allow_write=false enforces read-only sandbox and forbids GPU dispatch (budget_gpuh must be 0)")
        # Cumulative shared budget cap across paid GPU jobs of the same topic
        shared_cap = float(meta.get("shared_budget_cap") or cfg.get("topic_branch_budget_cap_gpuh", 999.0))
        used_budget = 0.0
        for rk, rec in (state.get("by_request_key") or {}).items():
            if rk == rid:
                continue
            if rec.get("topic") == topic and rec.get("kind") in ("branch_run", "validate") and rec.get("status") != "rejected":
                st_rk = rec.get("status")
                act_v = rec.get("actual_gpuh")
                if st_rk == "reconciled_not_run" and (act_v is None or (_is_finite_number(act_v) and float(act_v) == 0.0)):
                    used_budget += 0.0
                elif st_rk == "done" and _is_finite_number(act_v) and float(act_v) >= 0.0:
                    used_budget += float(act_v)
                else:
                    # Running, reconcile_needed, or done-with-unknown/invalid-cost conservatively keeps full reservation
                    used_budget += float(rec.get("budget_gpuh") or 0.0)
        if budget > 0 and used_budget + budget > shared_cap + 1e-9:
            errors.append(f"branch_run cumulative topic budget exceeded: used={used_budget:.2f} + req={budget:.2f} > cap={shared_cap:.2f} GPUh")

    if kind != "branch_run":
        iso_extra = str(meta.get("isolated_workdir") or meta.get("branch") or "").strip()
        if iso_extra:
            ok_iso, _, iso_err = _safe_isolated_workdir(repo_root, iso_extra, require_nested=bool(local and allow_write))
            if not ok_iso:
                errors.append(f"{kind} invalid isolated_workdir/branch: {iso_err}")
        elif local and allow_write and kind not in READONLY_KINDS:
            errors.append(f"{kind} with local_handoff and allow_write=true requires non-empty nested isolated_workdir")

    ev_digest = compute_evidence_digest(meta, body, req_path, repo_root)
    # P0-09: duplicate request key with different evidence_digest MUST be rejected
    existing_rk = (state.get("by_request_key") or {}).get(rid)
    if existing_rk and existing_rk.get("evidence_digest") and existing_rk["evidence_digest"] != ev_digest:
        errors.append(f"DUPLICATE_KEY_CONTENT_MISMATCH: request id={rid} already bound to digest {existing_rk['evidence_digest'][:12]}")

    if "fresh_thread" in meta and not isinstance(meta.get("fresh_thread"), bool):
        errors.append("fresh_thread must be a boolean")

    effective_allow_write = bool(allow_write and kind not in READONLY_KINDS)
    effective_allow_gpu = bool(allow_gpu and effective_allow_write and budget > 0)
    sandbox_mode = "workspace-write" if effective_allow_write else "read-only"
    network_access = bool(effective_allow_gpu) if sandbox_mode == "workspace-write" else False

    contract = {
        "id": rid,
        "kind": kind,
        "topic": topic,
        "from": sender_meta,
        "budget_gpuh": max(0.0, budget),
        "allow_gpu": effective_allow_gpu,
        "allow_write": effective_allow_write,
        "sandbox_mode": sandbox_mode,
        "network_access": network_access,
        "evidence_digest": ev_digest,
        "isolated_workdir": str(meta.get("isolated_workdir") or meta.get("branch") or ""),
        "stage": str(meta.get("stage") or "").strip(),
        "fresh_thread": bool(meta.get("fresh_thread") is True),
        "executor": str(meta.get("executor") or "").strip(),
    }
    if "planning_route" in meta:
        input_path = req_path.with_name("input.json")
        expected_path = repo_root / GENERAL_RUNTIME_DIR / "general" / topic / "bridge" / rid / "request.md"
        packet = {}
        packet_sha = None
        digests = re.findall(r"\bpacket_sha256=([a-f0-9]{64})(?![a-f0-9])", _strip_background_blocks(body))
        if (req_path == expected_path and req_path.resolve() == req_path and input_path.resolve() == input_path
                and input_path.relative_to(repo_root).as_posix() in ev_list and len(digests) == 1):
            try:
                with input_path.open("rb") as stream:
                    raw_packet = stream.read(_PLAN_PACKET_LIMIT + 1)
                if len(raw_packet) <= _PLAN_PACKET_LIMIT:
                    packet = json.loads(raw_packet)
                    packet_sha = hashlib.sha256(raw_packet).hexdigest()
            except (OSError, ValueError):
                pass
        if (meta["planning_route"] != GENERAL_MOTHER_PLAN or not local or kind != "analyze"
                or not re.fullmatch(r"NV\d+-\d{2,}", topic)
                or not re.fullmatch(re.escape(topic) + r"-general-plan-\d{4,}-[a-f0-9]{10}", rid)
                or "evidence_digest" in meta or contract["fresh_thread"]
                or not packet_sha or digests != [packet_sha] or not isinstance(packet, dict)
                or (packet.get("planning_route"), packet.get("request_id"), packet.get("role"))
                != (GENERAL_MOTHER_PLAN, rid, "plan")):
            errors.append("planning_route is reserved for the original local mother-window planning packet")
        else:
            contract.update(planning_route=GENERAL_MOTHER_PLAN, planning_packet_sha256=packet_sha)
    if "execution_route" in meta:
        route_version = meta["execution_route"]
        task_mode = meta.get("task_mode")
        expected_path = repo_root / GENERAL_RUNTIME_DIR / "general" / topic / "bridge" / rid / "request.md"
        if (route_version != GENERAL_EXECUTION_ROUTE
                or not re.fullmatch(r"NV\d+-\d{2,}", topic)
                or not re.fullmatch(re.escape(topic) + r"-general-execution-\d{4,}-[a-f0-9]{10}", rid)
                or req_path != expected_path or req_path.resolve() != req_path
                or kind not in ("validate", "branch_run") or not effective_allow_write
                or str(task_mode) not in GENERAL_EXECUTION_PROFILES
                or "evidence_digest" in meta):
            errors.append("execution_route is reserved for a versioned general execution request")
        else:
            contract["execution_route"] = route_version

    route = resolve_model_and_effort(kind, meta, body, cfg, contract)
    contract["route"] = route
    if route.get("blocked_hybrid"):
        if "execution_route" in contract:
            errors.append(f"HYBRID_SPLIT_REQUIRED: {route['reason']} (split independent judgment from execution)")
        else:
            errors.append(
                f"HYBRID_SPLIT_REQUIRED: {route['reason']} (split into independent judgment on Astra 6.3 High and instructed coding on Sol 6.2 High)"
            )
    elif "execution_route" in contract and not _general_execution_profile_matches(route, meta["task_mode"]):
        errors.append("general execution request resolved to the wrong model profile")
    if ("planning_route" in contract and (route["profile"], route["model"], route["effort"])
            != ("astra_high_analysis", "gpt-6.3-astra", "high")):
        errors.append("local mother-window planning resolved to the wrong model profile")
    return (len(errors) == 0), errors, contract


def _strict_str_field(rec: dict, key: str) -> tuple[bool, str]:
    val = rec.get(key)
    if val is None:
        return True, ""
    if not isinstance(val, str):
        return False, f"auditor PASS proof field {key!r} must be a string"
    return True, val.strip()


def _match_auditor_pass_record(
    rec: dict,
    *,
    topic: str,
    expected_version: str,
    disallowed_identities: set[str],
    require_lock_verified: bool = False,
) -> tuple[bool, str]:
    if not isinstance(rec, dict):
        return False, "auditor PASS proof record is not a JSON object"
    ok, role = _strict_str_field(rec, "role")
    if not ok or role.lower() != "auditor":
        return False, f"auditor PASS proof requires role='auditor' (got {rec.get('role')!r})"
    ok, status = _strict_str_field(rec, "status")
    if not ok or status.upper() != "RESOLVED":
        return False, f"auditor PASS proof status must be explicit 'RESOLVED' (got {rec.get('status')!r})"
    ok, verdict = _strict_str_field(rec, "verdict")
    if not ok or verdict.upper() != "PASS":
        return False, f"auditor PASS proof verdict must be PASS (got {rec.get('verdict')!r})"
    ok_iid, rec_iid = _strict_str_field(rec, "idea_id")
    ok_top, rec_top = _strict_str_field(rec, "topic")
    if not ok_iid or not ok_top:
        return False, "auditor PASS proof topic/idea_id must be a string"
    rec_topic = rec_iid or rec_top
    if not rec_topic or rec_topic.upper() != topic.upper():
        return False, f"auditor PASS proof topic mismatch ({rec_topic!r} != {topic!r})"
    versions: set[str] = set()
    for k in ("version", "evidence_version"):
        ok_v, val_v = _strict_str_field(rec, k)
        if not ok_v:
            return False, val_v
        if val_v:
            versions.add(val_v)
    if len(versions) > 1:
        return False, "auditor PASS proof has conflicting evidence_version fields"
    rec_ver = next(iter(versions), "")
    if not rec_ver or rec_ver.lower() == "legacy":
        return False, f"auditor PASS proof missing or invalid evidence_version ({rec_ver!r})"
    if expected_version and rec_ver != expected_version:
        return False, f"auditor PASS proof evidence_version mismatch ({rec_ver!r} != {expected_version!r})"
    if require_lock_verified:
        if rec.get("resolver_verified") is not True:
            return False, "auditor PASS proof in review_queue requires lock-verified resolver_verified=True"
    elif "resolver_verified" in rec and rec.get("resolver_verified") is not True:
        return False, "auditor PASS proof resolver identity was not verified under queue lock"
    reviewers: set[str] = set()
    explicit_reviewer = False
    for k in ("resolved_by", "resolver_cid", "reviewer", "auditor_cid"):
        ok_r, val_r = _strict_str_field(rec, k)
        if not ok_r:
            return False, val_r
        if val_r:
            reviewers.add(val_r)
            if k != "resolved_by":
                explicit_reviewer = True
    if len(reviewers) > 1:
        return False, "auditor PASS proof has conflicting reviewer fields"
    reviewer = next(iter(reviewers), "")
    if not reviewer:
        return False, "auditor PASS proof missing independent reviewer/resolver_cid identity"
    if not explicit_reviewer and rec.get("resolver_verified") is not True:
        return False, "auditor PASS proof resolved_by requires lock-verified resolver identity"
    rec_submitters: set[str] = set()
    for k in ("submitter_cid", "sender_cid", "executor", "author", "sender_lane"):
        ok_s, val_s = _strict_str_field(rec, k)
        if not ok_s:
            return False, val_s
        if val_s:
            rec_submitters.add(val_s.lower())
    if reviewer.lower() in disallowed_identities or reviewer.lower() in rec_submitters:
        return False, f"auditor PASS proof reviewer {reviewer!r} is not independent of submitter/executor"
    return True, ""


def _verify_auditor_pass_proof(
    *,
    topic: str,
    meta: dict,
    sender_meta: str,
    sender_mail: str,
    allowed_roots: list[Path],
) -> tuple[bool, str]:
    """Verify real independent auditor PASS proof (file existence, topic, version if specified, independent reviewer).

    Reuses existing valid independent auditor PASS records directly from review_queue.json when
    auditor_pass_ref is omitted, without forcing manual re-copying of long evidence_version hashes.
    """
    expected_ver = str(meta.get("evidence_version") or "").strip()
    disallowed = {
        str(x).strip().lower()
        for x in (
            sender_meta,
            sender_mail,
            meta.get("executor"),
            meta.get("submitter_cid"),
            meta.get("sender_cid"),
            meta.get("author"),
        )
        if str(x or "").strip()
    }
    ref_raw = str(meta.get("auditor_pass_ref") or "").strip()
    if ref_raw:
        ok_p, resolved, err_p = _safe_under_roots(ref_raw, allowed_roots)
        if not ok_p or resolved is None:
            return False, f"validate stage=confirm invalid auditor_pass_ref: {err_p}"
        if not resolved.is_file():
            return False, f"validate stage=confirm auditor_pass_ref file not found: {ref_raw}"
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            return False, f"validate stage=confirm auditor_pass_ref unreadable JSON: {exc}"
        rq_resolved = (QUEUE_DIR / "review_queue.json").resolve()
        is_queue_file = resolved.resolve() == rq_resolved or resolved.name.lower() == "review_queue.json"
        if is_queue_file:
            if not (isinstance(payload, dict) and isinstance(payload.get("items"), list)):
                return False, f"validate stage=confirm review_queue.json has invalid structure: {ref_raw}"
            candidates = [it for it in payload["items"] if isinstance(it, dict)]
            require_lock_verified = True
        else:
            if isinstance(payload, dict) and "items" in payload:
                if not isinstance(payload.get("items"), list):
                    return False, f"validate stage=confirm invalid review queue envelope (items must be list): {ref_raw}"
                candidates = [it for it in payload["items"] if isinstance(it, dict)]
                require_lock_verified = True
            elif isinstance(payload, dict):
                candidates = [payload]
                require_lock_verified = False
            elif isinstance(payload, list):
                candidates = [it for it in payload if isinstance(it, dict)]
                require_lock_verified = False
            else:
                candidates = []
                require_lock_verified = False
        if not candidates:
            return False, f"validate stage=confirm auditor_pass_ref contains no valid review records: {ref_raw}"
        last_err = "no matching auditor PASS record"
        for rec in candidates:
            ok_r, err_r = _match_auditor_pass_record(
                rec, topic=topic, expected_version=expected_ver, disallowed_identities=disallowed,
                require_lock_verified=require_lock_verified,
            )
            if ok_r:
                return True, ""
            last_err = err_r
        return False, f"validate stage=confirm auditor_pass_ref rejected: {last_err}"

    # Fallback only when auditor_pass_ref is omitted: verify real review_queue.json auditor PASS entry
    rq = QUEUE_DIR / "review_queue.json"
    if not rq.is_file():
        return False, "validate stage=confirm requires independent auditor PASS proof (auditor_pass_ref or review_queue PASS)"
    try:
        d = json.loads(rq.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False, "validate stage=confirm review_queue.json unreadable"
    for it in (d.get("items") or []):
        if isinstance(it, dict):
            ok_r, _ = _match_auditor_pass_record(
                it, topic=topic, expected_version=expected_ver, disallowed_identities=disallowed,
                require_lock_verified=True,
            )
            if ok_r:
                return True, ""
    return False, (
        f"validate stage=confirm requires matching independent auditor PASS in review_queue.json "
        f"(topic={topic}, evidence_version={expected_ver})"
    )


def _has_auditor_pass(topic: str, evidence_version: str = "") -> bool:
    rq = QUEUE_DIR / "review_queue.json"
    if not rq.is_file():
        return False
    try:
        d = json.loads(rq.read_text(encoding="utf-8-sig"))
        for it in d.get("items", []):
            ok_r, _ = _match_auditor_pass_record(
                it, topic=topic, expected_version=evidence_version, disallowed_identities=set(),
                require_lock_verified=True,
            )
            if ok_r:
                return True
    except (OSError, ValueError):
        pass
    return False


# ---------------------------------------------------------------- worker (P0-08 / P0-09)

BRIEF = """auto-research 已授权委托。按本地 AGENTS.override.md 和合同工作。
仓库 {repo}。合同 kind={kind}、sandbox={sandbox}、allow_gpu={allow_gpu}、budget_gpuh={budget_gpuh}。

- 委托 {req}，本轮隔离目录 {attempt_dir}（attempt_id={attempt_id}）。
- 先用预提取证据。遇到截断或缺项，按路径、行或键补查必要原件。大文件按相关片段或 JSON 键读取，相关只读查询可合并执行。沿用已加载的规则内容。
- {write_instruction}
- 回执 JSON 字段如下。kind、attempt_id、evidence_digest 由宿主绑定，提供时须与本轮一致。
  {{"id": "{rid}", "verdict": "OK|ISSUES|BLOCKED|DONE", "summary": "一句话", "findings": [{{"claim": "", "evidence": "路径#行或键", "severity": "fatal|major|minor"}}], "next": [""], "artifacts": [""], "gpuh": 0.0}}
- 宿主负责发信与签收。科学负结果和未决也按已有证据正常交付。遇到影响办理的缺项用 BLOCKED 并写明，成本未知填 null。
- {gpu_instruction}

==== 委托全文 ====
{text}
{context_pack_section}
"""


def _compact_json_obj(obj, depth: int = 0, max_depth: int = 4, max_list: int = 6):
    """Recursively shrink large JSON structures while preserving scalar metrics and keys."""
    if depth >= max_depth:
        if isinstance(obj, dict):
            return f"<dict keys={list(obj.keys())[:8]}>"
        if isinstance(obj, list):
            return f"<list len={len(obj)}>"
        return obj
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= 40:
                out["__truncated_keys__"] = len(obj) - 40
                break
            out[k] = _compact_json_obj(v, depth + 1, max_depth, max_list)
        return out
    if isinstance(obj, list):
        if len(obj) <= max_list:
            return [_compact_json_obj(x, depth + 1, max_depth, max_list) for x in obj]
        head = [_compact_json_obj(x, depth + 1, max_depth, max_list) for x in obj[:3]]
        tail = [_compact_json_obj(x, depth + 1, max_depth, max_list) for x in obj[-1:]]
        return head + [f"<... {len(obj) - 4} items omitted ...>"] + tail
    if isinstance(obj, str) and len(obj) > 300:
        return obj[:300] + f"...<len={len(obj)}>"
    return obj


def _extract_json_locator(data, locator: str):
    cur = data
    for part in [p for p in re.split(r"[./]", locator.strip()) if p]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


_PLAN_KEYS = (
    "binding", "research.subject", "research.decision", "research.research",
    "research.stage", "prior_closeout", "protocol_amendment", "effective_budget",
)
_PLAN_INLINE_LIMIT = 32_000
_PLAN_PACKET_LIMIT = 2 * 1024 * 1024


def _plan_context(meta, body, req_path, repo_root, evidence, *, max_bytes=_PLAN_INLINE_LIMIT):
    """Keep controller-bound reply fields exact, independently of evidence excerpts."""
    topic, rid = str(meta.get("topic", "")), str(meta.get("id", ""))
    if (meta.get("kind") != "analyze" or not re.fullmatch(r"NV\d+-\d{2,}", topic)
            or not re.fullmatch(re.escape(topic) + r"-general-plan-\d{4,}-[a-f0-9]{10}", rid)
            or req_path.parts[-5:] != ("general", topic, "bridge", rid, "request.md")
            or not req_path.is_relative_to(repo_root) or req_path.resolve() != req_path):
        return None, None, ""

    path = req_path.with_name("input.json")
    reference = path.relative_to(repo_root).as_posix()
    heading = f"\n==== 规划继承字段（原始 {reference}） ====\n"
    keys = "、".join(_PLAN_KEYS)
    fallback = f"按原件中的 JSON 键核对 {keys}；证据摘录只供定位。\n"
    applicable = any(_safe_under_roots(str(item), [repo_root])[1] == path and not _split_locator(str(item))[1]
                     for item in evidence)
    digests = re.findall(r"\bpacket_sha256\s*=\s*([a-f0-9]{64})(?![a-f0-9])", _strip_background_blocks(body))
    if not applicable or path.resolve() != path or len(digests) != 1:
        return path, None, heading + "委托未提供可核验的完整规划包引用。" + fallback

    # The topic record freezes these two files independently of contextual evidence
    # that can legitimately change between an old receipt and a later inspection.
    state_path = req_path.parents[2] / "state.json"
    record = None
    if state_path.resolve() == state_path and state_path.is_file():
        try:
            record = json.loads(state_path.read_text(encoding="utf-8-sig"))["requests"].get(rid)
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            pass
    if isinstance(record, dict):
        try:
            request_matches = hashlib.sha256(req_path.read_bytes()).hexdigest() == record["request_sha256"]
            packet_matches = record["packet"]["path"] == reference and record["packet"]["sha256"] == digests[0]
        except (OSError, KeyError, TypeError):
            request_matches = packet_matches = False
        if not request_matches or not packet_matches:
            return path, None, heading + "委托或规划包与 controller 原登记摘要不一致。请核对原件。\n"

    try:
        with path.open("rb") as stream:
            raw = stream.read(_PLAN_PACKET_LIMIT + 1)
        if len(raw) > _PLAN_PACKET_LIMIT:
            return path, None, heading + "规划包超过内联读取范围。" + fallback
        if hashlib.sha256(raw).hexdigest() != digests[0]:
            return path, None, heading + "规划包摘要与委托不一致。请核对原件及摘要。\n"
        packet = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        return path, None, heading + "宿主未能读取原规划包。" + fallback
    if (not isinstance(packet, dict) or packet.get("role", "plan") != "plan"
            or packet.get("request_id", rid) != rid):
        return path, None, heading + "规划包的角色或请求键与委托不一致。请核对原件。\n"

    exact, omitted, missing = {}, [], []
    research = packet.get("research")
    for key in _PLAN_KEYS:
        parent, _, name = key.rpartition(".")
        source = research if parent else packet
        if not isinstance(source, dict) or name not in source:
            if key not in {"research.decision", "research.stage", "protocol_amendment"}:
                missing.append(key)
            continue
        candidate = dict(exact)
        if parent:
            candidate[parent] = {**candidate.get(parent, {}), name: source[name]}
        else:
            candidate[name] = source[name]
        if len(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > max_bytes:
            omitted.append(key)
        else:
            exact = candidate

    mother = meta.get("planning_route") == GENERAL_MOTHER_PLAN
    if mother:
        directions = "下列原件约束本轮判断。控制器自动绑定身份、目标、调研、前次验收与已有决策。"
    else:
        directions = ("下列值来自已核摘要。将 binding 展开进 plan，把 research 下的 subject、research、已有 decision "
                      "分别原样填入 strategy 同名键，并把 prior_closeout 原样填进 strategy.closeout。")
    lines = [heading, directions]
    if exact:
        lines.extend(("```json", json.dumps(exact, ensure_ascii=False, separators=(",", ":")), "```"))
    if omitted:
        action = "完整补读" if mother else "完整补读后再填"
        lines.append(f"以下键超出内联额度，请按键{action}：" + "、".join(omitted) + "。")
    if missing:
        lines.append("包内未找到以下键，请查原件确认：" + "、".join(missing) + "。")
    if isinstance(research, dict) and "decision" not in research:
        lines.append("本包未给定 research.decision，按原委托形成战略决定。")
    remaining = {key: value for key, value in packet.items() if key not in {"binding", "research", "prior_closeout", "protocol_amendment"}}
    return path, remaining, "\n".join(lines) + "\n"


def _clip_utf8(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def _build_context_pack(meta: dict, req_path: Path, repo_root: Path, max_bytes: int = 16000, *, request_body="") -> str:
    """0-Token pre-extractor: inline compact excerpts of declared evidence files so GPT avoids 10+ blind shell reads."""
    ev_list = meta.get("evidence") or []
    if isinstance(ev_list, str):
        ev_list = _parse_list_value(ev_list)
    plan_input, plan_excerpt, plan_context = _plan_context(meta, request_body, req_path, repo_root, ev_list)
    if not ev_list or max_bytes <= 0:
        return plan_context
    allowed_roots = [repo_root.resolve(), repo_root.parent.resolve(), req_path.parent.resolve()]
    chunks: list[str] = []
    heading = "\n==== 预提取证据包（宿主 0-Token 生成，优先直接据此作答） ====\n"
    used = len(heading.encode("utf-8"))
    per_item_cap = max(1500, min(4200, max_bytes // max(1, len(ev_list))))

    for raw_ev in ev_list:
        raw_s = str(raw_ev).strip()
        if not raw_s:
            continue
        base, loc = _split_locator(raw_s)
        ok_p, resolved, _ = _safe_under_roots(raw_s, allowed_roots)
        if not ok_p or resolved is None or not resolved.is_file():
            continue
        is_plan_input = resolved == plan_input or plan_input is not None and repo_root / base == plan_input
        if is_plan_input and (plan_excerpt is None or loc):
            continue
        header = f"\n--- EVIDENCE: {raw_s} ({resolved.stat().st_size} B) ---\n"
        body = ""
        try:
            suf = resolved.suffix.lower()
            if suf == ".json":
                data = plan_excerpt if is_plan_input else json.loads(resolved.read_text(encoding="utf-8-sig"))
                sub = _extract_json_locator(data, loc) if loc else data
                if sub is None:
                    sub = data
                raw_dump = json.dumps(sub, ensure_ascii=False, indent=1)
                if len(raw_dump.encode("utf-8")) > per_item_cap:
                    raw_dump = json.dumps(_compact_json_obj(sub), ensure_ascii=False, indent=1)
                body = _clip_utf8(raw_dump, per_item_cap)
                if body != raw_dump:
                    body += "\n...<json truncated by host context_pack>"
            else:
                lines = resolved.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                m_rng = re.match(r"^L?(\d+)(?:[-–]L?(\d+))?$", loc, re.I) if loc else None
                if m_rng:
                    s_ln = max(1, int(m_rng.group(1)))
                    e_ln = min(len(lines), int(m_rng.group(2)) if m_rng.group(2) else s_ln + 80)
                    excerpt = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s_ln, e_ln + 1))
                elif len(lines) <= 140:
                    excerpt = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines))
                else:
                    head = [f"{i + 1}: {lines[i]}" for i in range(95)]
                    tail = [f"{i + 1}: {lines[i]}" for i in range(len(lines) - 35, len(lines))]
                    excerpt = "\n".join(head + [f"... ({len(lines) - 130} lines omitted; total {len(lines)} lines) ..."] + tail)
                body = _clip_utf8(excerpt, per_item_cap)
                if body != excerpt:
                    body += "\n...<text truncated by host context_pack>"
        except Exception as exc:
            body = f"<pre-extract error: {type(exc).__name__}: {exc}>"

        block = header + body + "\n"
        if used + len(block.encode("utf-8")) > max_bytes:
            rem = max_bytes - used
            if rem > 400:
                suffix = "\n...<context_pack total cap reached>\n"
                chunks.append(_clip_utf8(block, rem - len(suffix.encode("utf-8"))) + suffix)
            break
        chunks.append(block)
        used += len(block.encode("utf-8"))

    if not chunks:
        return plan_context
    return plan_context + heading + "".join(chunks)


def resolve_codex(cfg: dict) -> str:
    p = cfg.get("codex") or ""
    if p and Path(p).is_file():
        return p
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "$p=(Get-CimInstance Win32_Process -Filter \"Name='codex.exe'\" | "
                              "Where-Object { $_.ExecutablePath -like '*WindowsApps*' } | Select-Object -First 1).ExecutablePath; "
                              "if (-not $p) { $i=(Get-AppxPackage -Name OpenAI.Codex | Sort-Object Version -Descending | "
                              "Select-Object -First 1).InstallLocation; if ($i) { $p=Join-Path $i 'app\\resources\\codex.exe' } }; $p"],
                             capture_output=True, text=True, timeout=30,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    cache = QUEUE_DIR / "gpt_bridge_codex_path.txt"
    if out and Path(out).is_file():
        try:
            cache.write_text(out, encoding="utf-8")
        except OSError:
            pass
        return out
    try:
        cached = cache.read_text(encoding="utf-8").strip()
    except OSError:
        cached = ""
    return cached if cached and Path(cached).is_file() else p


def _extract_json_from_text(text: str) -> dict | None:
    """Allow read-only codex exec to emit JSON reply in its final output message for host-side writing."""
    s = (text or "").strip()
    if not s:
        return None
    try:
        return _load_json_object_strict(s.encode("utf-8"), "readonly last_message JSON")
    except ValueError:
        pass
    for m in re.finditer(r"```json\s*(\{.*?\})\s*```", s, re.S):
        try:
            return _load_json_object_strict(m.group(1).encode("utf-8"), "readonly last_message fenced JSON")
        except ValueError:
            continue
    return None


def _has_active_gpu_work(topic: str, rid: str, *, require_store=False) -> list[str]:
    """P0-09: before retrying after timeout/crash, check if gpu_tasks.json still holds active work for this request."""
    store = QUEUE_DIR / "gpu_tasks.json"
    if not store.is_file():
        return ["gpu_tasks_missing"] if require_store else []
    try:
        tasks = json.loads(store.read_text(encoding="utf-8-sig"))["tasks"]
        if not isinstance(tasks, list) or any(not isinstance(row, dict) for row in tasks):
            return ["gpu_tasks_unreadable"]
    except (OSError, ValueError, TypeError, KeyError):
        return ["gpu_tasks_unreadable"]
    active = []
    for t in tasks:
        related = (t.get("topic") == topic and t.get("lane") == "gpt"
                   or rid and (rid in str(t.get("note") or "") or rid in str(t.get("argv_task") or "")))
        if related and (t.get("status") not in {"done", "failed", "cancelled"} or t.get("reconcile_needed")):
            active.append(f"{t.get('id')}:{t.get('status')}@{t.get('node') or '-'}")
    return active


def _known_no_active_gpu(req, *, require_store):
    try:
        meta = parse_request(req)["meta"]
        if meta.get("allow_gpu") is False:
            return True
        return not _has_active_gpu_work(meta["topic"], meta["id"], require_store=require_store)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _run_codex(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
    """Track CLI progress and bound inactivity without ending queue jobs."""
    warning = float(cfg["stall_warn_s"])
    stall = float(cfg["stall_timeout_s"])
    began = progress = time.monotonic()
    count = 0
    warned = False
    seen = set()
    completed = None

    def publish(phase, now):
        try:
            _atomic(attempt_dir / "progress.json", {"phase": phase, "updated_at": _now(),
                    "elapsed_s": round(now - began, 1), "idle_s": round(now - progress, 1),
                    "progress_events": count})
        except OSError:
            pass

    prompt_path = attempt_dir / "prompt.stdin"
    runner = None
    try:
        prompt_path.write_bytes(prompt)
        with prompt_path.open("rb") as source:
            runner = subprocess.Popen(argv, stdin=source, stdout=log, stderr=subprocess.STDOUT, env=env,
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        publish("starting", began)
        while True:
            try:
                rc = runner.wait(timeout=2)
                publish("exited", time.monotonic())
                return rc
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            with log_path.open("rb") as trace:
                trace.seek(offset)
                for line in trace:
                    if not line.endswith(b"\n"):
                        break
                    offset += len(line)
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "turn.completed":
                        completed = now
                    item = event.get("item") or {}
                    if not isinstance(item, dict):
                        continue
                    useful = (event.get("type") == "thread.started" or event.get("type") == "item.completed"
                              and item.get("type") in {"command_execution", "file_change", "mcp_tool_call", "web_search"})
                    kind = item.get("type")
                    command = str(item.get("command") or "")
                    if kind == "mcp_tool_call" and re.search(r"(?:wait|poll|sleep)", str(item.get("tool") or ""), re.I):
                        continue
                    if kind == "command_execution" and (not item.get("aggregated_output")
                            or re.search(r"(?i)\b(?:start-sleep|wait-process|sleep|wait_job_done)\b", command)):
                        continue
                    payload = (kind, command, str(item.get("server")), str(item.get("tool")), str(item.get("changes")))
                    if not useful or payload in seen:
                        continue
                    seen.add(payload)
                    progress = now
                    count += 1
                    warned = False
            claimed = (req.parent / "start.json").exists()
            if completed is not None and now - completed >= float(cfg["exit_grace_s"]):
                publish("completed_cli_exit_timeout", now)
                return -11
            if warning > 0 and now - progress >= warning and not warned:
                publish("waiting_after_start" if claimed else "no_progress", now)
                warned = True
            elif not warned:
                publish("running" if count else "starting", now)
            hard_timeout = now - began >= float(cfg["timeout_s"])
            soft_timeout = stall > 0 and now - progress >= stall and _known_no_active_gpu(req, require_store=claimed)
            if hard_timeout or soft_timeout:
                # This process is the Codex CLI. The detached GPU executor is never killed here.
                publish("runtime_timeout" if hard_timeout else "stall_timeout", now)
                return -9 if hard_timeout else -10
    except OSError as exc:
        log.write(f"codex launch or progress IO failed: {exc}\n".encode("utf-8"))
        if runner is not None:
            return -1
        if getattr(exc, "winerror", None) in {32, 33, 1450, 1460} or exc.errno in {
            errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT,
        }:
            return CLI_START_TRANSIENT
        return 127
    finally:
        # Act only on the direct Codex CLI child, never on a process group or GPU job.
        if runner is not None and runner.poll() is None:
            try:
                runner.kill()
                runner.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            prompt_path.unlink(missing_ok=True)
        except OSError:
            pass


def cmd_run(a) -> int:
    mid = a.mail
    job = _state()["jobs"].get(mid)
    attempt = getattr(a, "attempt", None)
    if (not job or job.get("status") != "running" or attempt and attempt != job.get("attempt_id")
            or not _claim_worker(mid, job)):
        return 2
    job = _state()["jobs"][mid]
    rc, note = -1, None
    try:
        info = load_config_info()
        if not info["ok"] or info["status"] == "disabled":
            note = "Bridge configuration stopped this worker before model launch"
            rc = 127
        else:
            cfg = info["config"]
            cfg["codex"] = resolve_codex(cfg)
            rc = _execute_job(mid, job, cfg)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
        note = f"Bridge worker interrupted: {exc}"
    finally:
        try:
            if job.get("local_handoff") and rc == 0:
                try:
                    _record_local_completion(job)
                except (OSError, ValueError):
                    pass
            _finish(mid, rc, note=note, expected_attempt=job["attempt_id"],
                    expected_worker_pid=job.get("worker_pid"))
        finally:
            if job.get("local_handoff"):
                _kick_local(job["contract"]["topic"])
    return 0


def _execute_job(mid, job, cfg):
    recovery = None
    if job.get("local_handoff"):
        local = _local_controller(cfg)
        area = local.path(job["contract"]["topic"])
        import general_local
        state = general_local.read_state(area)
        record = state["requests"][job["contract"]["id"]]
        if job.get("resume_mode"):
            with general_local.lock(area / ".lock"):
                recovery = general_local.validate_recovery(local, area, general_local.read_state(area), record, job)
            if recovery["mode"] != job["resume_mode"]:
                raise ValueError("original recovery evidence changed before execution")
            verified_path = recovery["path"]
        else:
            verified_path = general_local.validate_request(local, area, state, record)
        if record.get("local_handoff") != job["local_handoff"] or str(verified_path) != job["request"]:
            raise ValueError("worker request does not match its local handoff")
    req = Path(job["request"])
    contract = job["contract"]
    attempt_id = job["attempt_id"]
    r = parse_request(req)
    meta = r["meta"]
    if "execution_route" in meta or "execution_route" in contract:
        if (meta.get("execution_route") != GENERAL_EXECUTION_ROUTE
                or contract.get("execution_route") != GENERAL_EXECUTION_ROUTE
                or not _general_execution_profile_matches(contract.get("route"), meta.get("task_mode"))):
            raise ValueError("worker has the wrong frozen general execution model profile")
        state_path = req.parents[2] / "state.json"
        recorded = json.loads(state_path.read_text(encoding="utf-8-sig"))["requests"][contract["id"]]
        if (recorded["role"] != "execution" or recorded["contract"] != contract
                or recorded["request"] != req.relative_to(Path(cfg["repo"]).resolve()).as_posix()
                or recorded["request_sha256"] != hashlib.sha256(req.read_bytes()).hexdigest()):
            raise ValueError("worker does not match the original general execution request")
    attempt_dir = req.parent / "attempts" / attempt_id
    if attempt_dir.resolve() != attempt_dir:
        raise ValueError("redirected original attempt")
    attempt_dir.mkdir(parents=True, exist_ok=True)
    if recovery:
        interrupted = attempt_dir / f"interrupted-{job['recovery_generation']}"
        interrupted.mkdir(exist_ok=True)
        for name in ("reply.json", "reply.md", "last_message.txt", "host-completion.json"):
            original, archive = attempt_dir / name, interrupted / name
            if original.exists():
                if original.resolve() != original or archive.exists():
                    raise ValueError("original recovery output cannot be archived uniquely")
                os.replace(original, archive)
    rid = contract["id"]
    kind = contract["kind"]

    is_readonly = (contract.get("sandbox_mode") == "read-only") or (kind in READONLY_KINDS)
    if is_readonly:
        write_instruction = (
            f"你是只读模式（read-only），不可修改仓库。请将最终回复直接输出为一个 JSON 对象（或 ```json ... ``` 代码块），"
            f"由宿主自动绑定本轮机器字段并代为写入 `{req.parent}\\reply.json` 和 `reply.md`。"
        )
        gpu_instruction = "只读分析并交 JSON；用卡和文件写入由获准的其他角色处理。"
    else:
        write_instruction = (
            f"完成后必须将无 BOM UTF-8 回执写入本轮隔离目录 `{attempt_dir}\\reply.json` 和 `{attempt_dir}\\reply.md`。"
            f"不要覆写上层旧 reply.json（由宿主核验后统一晋升）。"
        )
        if job.get("local_handoff"):
            gpu_tool = _controller_code_dir(Path(cfg["repo"])) / "general_gpu_resume.py"
            gpu_instruction = (
                f"获准用卡只通过 `python -B -X utf8 \"{gpu_tool}\" submit-once --lane gpt --topic {contract['topic']} "
                f"--note {rid} --stage {contract['stage']} --est-gpuh <估计> ... -- --task {rid} ...`。"
                f"阻塞等待用 `python -B -X utf8 \"{QUEUE_DIR / 'gpu_queue.py'}\" wait --id <原队列ID>`，"
                "按原 ID 跟踪和收果，终态不再次提交。"
                "长训练复制 scripts/controller_v14/training_checkpoint.py 随原任务上传，按 scripts/controller_v14/general_docs/training_checkpoint.md "
                "在同题、原请求、原尝试及同协议/输入指纹下保存和恢复全状态和已完成结果。"
                "确认原进程已经起训后传 resume_only=True。"
            )
        else:
            gpu_instruction = (
                f"用卡（仅 allow_gpu=True 时）：在 AUTO_RESEARCH_MODE=explore 下调用 "
                f"`python -X utf8 {QUEUE_DIR}\\gpu_queue.py submit --lane gpt --topic {contract['topic']} --note {rid} -- ...`；"
            )
        gpu_instruction += (
            f"修改只写指定隔离目录/分支 `{contract.get('isolated_workdir')}`。"
            "按合同使用受管队列的进程组隔离、远端 --remote-timeout 和适用的 --remote-cpu-limit。"
        )
        if os.name == "nt":
            gpu_instruction += (
                "Windows：优先复用现成 Python 和依赖。依赖初始化或安装串行进行，使用缓存和有限重试。"
                "PowerShell 中文输出先设置 [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)。"
                "沙箱初始化等待时不要并发重复发 shell 命令或切换到 Computer Use。"
            )
        if job.get("local_handoff"):
            contract = {**contract, "local_topic_dir": str(area)}
            ok_iso, iso_resolved, iso_err = _safe_isolated_workdir(
                Path(cfg["repo"]), contract.get("isolated_workdir") or "", require_nested=True
            )
            if not ok_iso or iso_resolved is None:
                raise ValueError(iso_err)
            isolated_parent = iso_resolved.parent
            isolated_parent.mkdir(parents=True, exist_ok=True)

    if recovery:
        mode = recovery["mode"]
        recovery_instruction = "宿主确认本机已重启。接续原委托、原尝试及已有实物。"
        if mode in {"local_prep", "collect_gpu"}:
            recovery_instruction += (
                "原 start 已登记，跳过委托中的 start 命令。"
                f"原令牌为 {recovery['token']}，仅用于绑定原回执，勿输出到终端或交给队列。"
            )
        if mode == "local_prep":
            recovery_instruction += "检查原隔离区已有脚本、产物和检查点，只恢复仍未完成的本地准备和获准的首次提交。"
        if mode == "collect_gpu":
            recovery_instruction += (
                f"原 GPU 作业 {recovery['gpu_id']} 已达终态。只从原作业收集本地已有产物、核实成本并写原回执。"
                "禁止再次提交、重训或修改队列。费用缺件保持未决。"
            )
            contract.update(allow_gpu=False, network_access=False, receipt_only_recovery=True)
        gpu_instruction = recovery_instruction + " " + gpu_instruction if mode != "collect_gpu" else recovery_instruction

    ctx_pack = _build_context_pack(
        r["meta"], req, Path(cfg["repo"]), max_bytes=int(cfg.get("context_pack_max_bytes", 16000) or 16000),
        request_body=r["body"],
    )
    if ctx_pack:
        try:
            (attempt_dir / "context_pack.md").write_text(ctx_pack, encoding="utf-8")
        except OSError:
            pass

    route = contract.get("route") or resolve_model_and_effort(kind, r.get("meta") or {}, r.get("body") or "", cfg, contract)
    run_effort = route["effort"]

    brief = BRIEF.format(
        repo=cfg["repo"], kind=kind, sandbox=contract["sandbox_mode"],
        allow_gpu=contract["allow_gpu"], budget_gpuh=contract["budget_gpuh"],
        req=req, attempt_dir=attempt_dir, attempt_id=attempt_id,
        write_instruction=write_instruction, gpu_instruction=gpu_instruction,
        rid=rid, ev_digest=contract["evidence_digest"], text=r["text"][:12000],
        context_pack_section=ctx_pack,
    )
    logs = QUEUE_DIR / LOGS
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{mid}.log"
    last_msg_path = attempt_dir / "last_message.txt"
    if job.get("local_handoff") and not is_readonly and contract["allow_gpu"] and (
            not recovery or recovery["mode"] in {"unstarted", "local_prep"}):
        contract["gpu_submission_identity"] = dict(
            CODEX_GENERAL_GPU_REQUEST=rid, CODEX_GENERAL_GPU_ATTEMPT=attempt_id,
            CODEX_GENERAL_GPU_MAIL=mid, CODEX_GENERAL_GPU_TOPIC=contract["topic"],
        )

    mother = contract.get("planning_route") == GENERAL_MOTHER_PLAN
    scope_key = None
    if mother:
        if not job.get("local_handoff") or not is_readonly:
            raise ValueError("mother-window planning must run as a local read-only request")
        resume_tid, lease_id, reuse_reason = _acquire_mother_thread(contract["topic"], req.parents[2], attempt_id)
        if not lease_id:
            raise RuntimeError(f"mother-window lease is unavailable: {reuse_reason}")
        if recovery and recovery["mode"] == "plan" and not resume_tid:
            try:
                telemetry = _mother_log_telemetry(log_path, attempt_id)
                interrupted_thread = telemetry.get("thread_id")
                mothers = _read_threads().get("mothers", {})
                own = mothers.get(contract["topic"], {})
                retired = {row.get("thread_id") for row in own.get("history", [])}
                elsewhere = {row.get("thread_id") for topic, row in mothers.items() if topic != contract["topic"]}
                if interrupted_thread and interrupted_thread not in (retired | elsewhere):
                    resume_tid, reuse_reason = interrupted_thread, "original_interrupted_mother_turn"
            except (OSError, ValueError, TypeError, AttributeError):
                pass
    else:
        scope_key = _thread_scope_key(contract, route)
        resume_tid, lease_id, reuse_reason, _ = _acquire_reusable_thread(scope_key, cfg, attempt_id)
    argv = build_codex_argv(cfg, contract, route, last_msg_path, req, attempt_dir, resume_thread_id=resume_tid)

    env = dict(os.environ, AUTO_RESEARCH_MODE="explore", AUTO_RESEARCH_QUEUE_DIR=str(QUEUE_DIR),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_NO_INPUT="1", PIP_DEFAULT_TIMEOUT="45", PIP_RETRIES="1")
    if job.get("local_handoff"):
        for key in ("AUTO_RESEARCH_DIRECTION", "AUTO_RESEARCH_DIRECTION_SESSION", "ANTIGRAVITY_CONVERSATION_ID", "AUTO_RESEARCH_ROLE"):
            env.pop(key, None)
        if not is_readonly:
            env["PIP_CACHE_DIR"] = str(isolated_parent / ".pip-cache")
            for key in ("REQUEST", "ATTEMPT", "MAIL", "TOPIC"):
                env.pop("CODEX_GENERAL_GPU_" + key, None)
            env.update(contract.get("gpu_submission_identity", {}))
    def _invoke(call_argv: list[str], mode_tag: str, used_tid: str | None) -> tuple[int, bytes]:
        with open(log_path, "ab") as log:
            log.write(
                f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {job['attempts']} ({attempt_id}) "
                f"profile={route['profile']} model={route['model']} effort={run_effort} sandbox={contract['sandbox_mode']} "
                f"thread_mode={mode_tag} thread_id={used_tid or 'new'} reuse={reuse_reason}\n".encode()
            )
            log.flush()
            start_pos = log.tell()
            call_rc = _run_codex(call_argv, brief.encode("utf-8"), log, log_path, start_pos, env,
                                 cfg, attempt_dir, req)
            log.flush()
        if job.get("local_handoff") and call_rc == 0:
            try:
                _record_local_completion(job)
            except (OSError, ValueError):
                pass
        try:
            with open(log_path, "rb") as rf:
                rf.seek(start_pos)
                delta = rf.read()
        except OSError:
            delta = b""
        return call_rc, delta

    retried_start = False

    def invoke_with_start_retry(call_argv, mode_tag, used_tid):
        nonlocal retried_start
        result = _invoke(call_argv, mode_tag, used_tid)
        if result[0] != CLI_START_TRANSIENT or retried_start or not job.get("local_handoff"):
            return result
        if not is_readonly:
            workdir = Path(cfg["repo"]) / contract["isolated_workdir"]
            if (workdir.exists() or (req.parent / "start.json").exists()
                    or (req.parent / "start-denied.json").exists()):
                return result
        # Reload the original authority and due date before a repeat of a failed process creation.
        if recovery:
            current = general_local.validate_recovery(local, area, general_local.read_state(area), record, job)
            if current != recovery:
                return result
        else:
            general_local.validate_request(local, area, general_local.read_state(area), record)
        retried_start = True
        return _invoke(call_argv, mode_tag + "_prelaunch_retry", used_tid)

    reused_now = bool(resume_tid)
    rc = 127
    rep_ok = False
    telem: dict = {}
    rotation = None
    try:
        rc, delta_bytes = invoke_with_start_retry(argv, "resume" if reused_now else "fresh", resume_tid)
        if rc == -11 and _valid_attempt_reply(attempt_dir, contract, attempt_id) is not None:
            rc = 0
        rep_ok = _valid_attempt_reply(attempt_dir, contract, attempt_id) is not None if rc == 0 else False

        # A mother window rotates only when the original thread cannot be used.
        # Ordinary read-only analysis retains the existing cache fallback.
        if mother and reused_now and not rep_ok and rc not in (0, -9):
            rotation = _mother_resume_failure(delta_bytes)
        if is_readonly and reused_now and not rep_ok and rc not in (-9, CLI_START_TRANSIENT) and (not mother or rotation):
            try:
                last_msg_path.unlink(missing_ok=True)
                (attempt_dir / "reply.json").unlink(missing_ok=True)
            except OSError:
                pass
            reused_now = False
            resume_tid = None
            fresh_argv = build_codex_argv(cfg, contract, route, last_msg_path, req, attempt_dir, resume_thread_id=None)
            rc, delta_bytes = invoke_with_start_retry(fresh_argv, "fresh_fallback", None)
            if rc == -11 and _valid_attempt_reply(attempt_dir, contract, attempt_id) is not None:
                rc = 0
            rep_ok = _valid_attempt_reply(attempt_dir, contract, attempt_id) is not None if rc == 0 else False

        telem = _parse_codex_json_telemetry(delta_bytes, fallback_thread_id=resume_tid)
    finally:
        try:
            if mother:
                reply = _valid_attempt_reply(attempt_dir, contract, attempt_id) if rep_ok else None
                _release_mother_thread(contract["topic"], lease_id, rid, attempt_id, telem,
                                       bool(reply and reply["verdict"] in {"OK", "DONE"}), rotation)
            else:
                _release_or_update_thread(
                    scope_key, lease_id, thread_id=telem.get("thread_id"), telemetry=telem,
                    reused=reused_now, ok=rep_ok, topic=contract["topic"], rid=rid,
                )
        except (OSError, RuntimeError, ValueError, SystemExit):
            # Cache bookkeeping cannot prevent releasing the model slot.
            pass
    return rc


def _valid_attempt_reply(attempt_dir: Path, contract: dict, attempt_id: str) -> dict | None:
    """P0-09: validate ONLY this isolated attempt's output; stale parent reply.json is NEVER accepted.

    Host binds machine fields (kind, attempt_id, evidence_digest) from this isolated attempt so GPT
    is not forced to transcribe 64-char hashes; however, if the reply explicitly provides any of
    those fields and it conflicts with the active task, the reply is still rejected.
    """
    cand_paths = [attempt_dir / "reply.json"]
    rep = None
    for p in cand_paths:
        if p.is_file():
            try:
                rep = _load_json_object_strict(p.read_bytes(), f"attempt reply {p.name}")
                break
            except (OSError, ValueError):
                return None
    is_readonly = (contract.get("sandbox_mode") == "read-only") or (contract.get("kind") in READONLY_KINDS)
    if rep is None and is_readonly:
        lm = attempt_dir / "last_message.txt"
        if lm.is_file():
            try:
                rep = _extract_json_from_text(lm.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                return None
    if not isinstance(rep, dict):
        return None
    if rep.get("id") != contract["id"] or rep.get("verdict") not in VERDICTS:
        return None
    for field, expected in (("kind", contract["kind"]), ("attempt_id", attempt_id), ("evidence_digest", contract["evidence_digest"])):
        if field in rep and rep[field] not in (None, ""):
            if not isinstance(rep[field], str) or rep[field] != expected:
                return None
    rep = dict(rep)
    rep["kind"] = contract["kind"]
    rep["attempt_id"] = attempt_id
    rep["evidence_digest"] = contract["evidence_digest"]
    if contract.get("planning_route") == GENERAL_MOTHER_PLAN:
        general = rep.get("general")
        if general is None and rep["verdict"] == "BLOCKED":
            general = {}
        if not isinstance(general, dict):
            return None
        frozen = {"role": "plan", "packet_sha256": contract["planning_packet_sha256"]}
        if any(key in general and general[key] != value for key, value in frozen.items()):
            return None
        rep["general"] = {**general, **frozen}
    if "gpuh" not in rep:
        rep["gpuh"] = 0.0 if is_readonly else None
    return rep


def _deliver_reply_and_ack(mid: str, job: dict, rep: dict, req_dir: Path) -> None:
    """P0-09: idempotent single-sender delivery + ack; routes retired recipients to monitor and escalates late fatal."""
    contract = job["contract"]
    rid = contract["id"]
    topic = contract["topic"]
    to = contract["from"] or job.get("sender") or "monitor"
    has_fatal = any(isinstance(f, dict) and str(f.get("severity", "")).lower() == "fatal"
                    for f in (rep.get("findings") or []))
    late_tag = "[LATE_FATAL_REAUDIT] " if has_fatal else ""
    subject = f"{late_tag}[GPT回执][{rep.get('kind', '?')}] {topic} {rep['verdict']}"
    body = f"request_id={rid} attempt={rep.get('attempt_id', '-')} gpuh={rep.get('gpuh')}\n{rep.get('summary', '')}"[:3500]
    ref = str((req_dir / "reply.md") if (req_dir / "reply.md").is_file() else (req_dir / "reply.json"))

    if not job.get("reply_sent"):
        try:
            ar_mail.send("gpt", to, subject, body, refs=[ref], reply_to=mid, push=False, qdir=QUEUE_DIR)
        except ValueError:
            ar_mail.send("gpt", "monitor", f"{subject}（原收件 {to} 已退役/不可达）", body, refs=[ref], reply_to=mid,
                         push=False, qdir=QUEUE_DIR)
        if has_fatal and to not in ("auditor", "controller"):
            # Escalate fatal findings so auditor/monitor can re-adjudicate that evidence version
            for esc in ("auditor", "monitor"):
                try:
                    ar_mail.send("gpt", esc, f"[LATE_FATAL_REAUDIT] {topic} ({rid})", body, refs=[ref],
                                 reply_to=mid, push=False, qdir=QUEUE_DIR)
                except ValueError:
                    pass
        _mutate(lambda st: st["jobs"][mid].update(reply_sent=True))

    if not job.get("mail_acked"):
        try:
            ar_mail.ack("gpt", [mid], note=f"GPT 宿主已唯一回执 {rep['verdict']}", qdir=QUEUE_DIR)
        except (FileNotFoundError, ValueError):
            pass
        _mutate(lambda st: st["jobs"][mid].update(mail_acked=True))


_UNSET_CAS = object()


def _release_slot(mid, job, rc, status, *, note=None, verdict=None, actual_gpuh=None, reply_sha256=None,
                  expected_worker_pid=_UNSET_CAS):
    rid, attempt = job["contract"]["id"], job["attempt_id"]

    def release(state):
        current = state["jobs"].get(mid)
        if (not current or current["status"] != job["status"] or current["attempt_id"] != attempt
                or current.get("recovery_generation") != job.get("recovery_generation")):
            return False
        if expected_worker_pid is not _UNSET_CAS and current.get("worker_pid") != expected_worker_pid:
            return False
        update = {"status": status, "note": note, "verdict": verdict}
        if status == "retry":
            current["not_before"] = _now() + 300
        else:
            update["ended"] = _now()
        current.update(update, pid=None, worker_pid=None, rc=rc)
        if job.get("local_handoff"):
            current["local_receipt"] = status == "done"
        if reply_sha256:
            current["reply_sha256"] = reply_sha256
        indexed = state["by_request_key"].get(rid)
        if indexed and indexed.get("primary_mail") == mid and indexed.get("attempt_id") == attempt:
            indexed.update(update, actual_gpuh=actual_gpuh)
        return True
    return _mutate(release)


def _publish_reply(req, attempt_dir, rep):
    reply = req.parent / "reply.json"
    _atomic(reply, rep)
    md = attempt_dir / "reply.md"
    try:
        (req.parent / "reply.md").write_text(md.read_text(encoding="utf-8-sig") if md.is_file() else
                                             f"# {rep['verdict']}\n\n{rep.get('summary', '')}\n", encoding="utf-8")
    except (OSError, UnicodeError):
        # A markdown rendering failure cannot invalidate the machine receipt.
        pass
    return hashlib.sha256(reply.read_bytes()).hexdigest()


def _deliver_done(mid):
    """Legacy mail delivery is independently recoverable after slot release."""
    with _lock(f"{LOGS}/{mid}.delivery.lock", blocking=False) as got:
        if not got:
            return
        job = _state()["jobs"].get(mid)
        if not job or job["status"] != "done" or job.get("local_handoff") or job.get("mail_acked"):
            return
        if job.get("reply_sent"):
            try:
                ar_mail.ack("gpt", [mid], note="deferred ack recovery", qdir=QUEUE_DIR)
            except (FileNotFoundError, ValueError):
                pass
            _mutate(lambda s: s["jobs"][mid].update(mail_acked=True))
            return
        sha = job.get("reply_sha256")
        if not sha:
            return
        req_dir = Path(job["request"]).parent
        raw = (req_dir / "reply.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("promoted Bridge reply changed before delivery")
        _deliver_reply_and_ack(mid, job, json.loads(raw), req_dir)


def _finish(mid: str, rc: int, *, note=None, expected_attempt=None, expected_worker_pid=_UNSET_CAS) -> None:
    cfg = config()
    st = _state()
    job = st["jobs"].get(mid)
    if not job or job["status"] != "running":
        return
    if expected_attempt is not None and job.get("attempt_id") != expected_attempt:
        return
    if expected_worker_pid is not _UNSET_CAS and job.get("worker_pid") != expected_worker_pid:
        return
    if job.get("local_handoff"):
        _finish_local(mid, job, rc, note, expected_worker_pid=expected_worker_pid)
        return
    req = Path(job["request"])
    contract = job["contract"]
    rid = contract["id"]
    attempt_id = job["attempt_id"]
    attempt_dir = req.parent / "attempts" / attempt_id

    # Non-zero exit code NEVER counts as valid success even if a partial reply.json exists
    rep = _valid_attempt_reply(attempt_dir, contract, attempt_id) if rc == 0 else None

    if rep is None:
        # P0-09 & write-safety guard: check active GPU work OR write-task execution artifacts before any retry!
        active_gpu = _has_active_gpu_work(contract["topic"], rid)
        is_readonly_task = (contract.get("sandbox_mode") == "read-only") or (contract.get("kind") in READONLY_KINDS)
        write_artifacts = []
        if not is_readonly_task:
            if (req.parent / "start.json").exists():
                write_artifacts.append("start.json")
            iso_rel = str(contract.get("isolated_workdir") or "").strip()
            if iso_rel:
                iso_path = Path(cfg["repo"]) / iso_rel
                if iso_path.exists():
                    write_artifacts.append(f"workdir:{iso_rel}")
        if active_gpu or write_artifacts or (rc in {-1, -9, -10, -11} and not is_readonly_task):
            details = ", ".join(active_gpu + write_artifacts) or "write_or_gpu_timeout"
            reason = (f"timeout/failure with active GPU or write side effects ({details}); "
                      f"suspended for reconciliation without re-dispatch")
            _release_slot(mid, job, rc, "reconcile_needed", note=reason, expected_worker_pid=expected_worker_pid)
            return

        if job["attempts"] < int(cfg["max_attempts"]):
            _release_slot(mid, job, rc, "retry", note=note, expected_worker_pid=expected_worker_pid)
            return

        rep = {
            "id": rid,
            "kind": contract["kind"],
            "attempt_id": attempt_id,
            "evidence_digest": contract["evidence_digest"],
            "verdict": "BLOCKED",
            "summary": f"GPT 宿主：codex exec {job['attempts']} 次未产出合法本轮回执（rc={rc}），见 offline-queue\\{LOGS}\\{mid}.log",
            "findings": [],
            "next": ["检查委托合同、codex 登录态与日志"],
            "artifacts": [],
            "gpuh": None,
            "gpuh_status": "unknown",
        }
    cur_job = _state()["jobs"].get(mid)
    if (not cur_job or cur_job.get("status") != "running" or cur_job.get("attempt_id") != attempt_id
            or (expected_worker_pid is not _UNSET_CAS and cur_job.get("worker_pid") != expected_worker_pid)):
        return
    try:
        sha = _publish_reply(req, attempt_dir, rep)
    except (OSError, ValueError) as exc:
        _release_slot(mid, job, rc, "reconcile_needed", note=f"Original Bridge reply could not be promoted: {exc}",
                      expected_worker_pid=expected_worker_pid)
        return
    raw_gpuh = rep.get("gpuh")
    rep_gpuh = float(raw_gpuh) if _is_finite_number(raw_gpuh) and float(raw_gpuh) >= 0.0 else None
    if _release_slot(mid, job, rc, "done", verdict=rep["verdict"], actual_gpuh=rep_gpuh, reply_sha256=sha,
                     expected_worker_pid=expected_worker_pid):
        try:
            _deliver_done(mid)
        except (OSError, RuntimeError, ValueError):
            # The existing tick resumes mail delivery from the committed receipt.
            pass


def _reject_before_spawn(mid: str, msg: dict, req_path: Path | None, rid: str, kind: str, topic: str, reasons: list[str]) -> None:
    """Zero-execution contract rejection: writes BLOCKED reply, sends once, acks mail."""
    summary = "GPT 权限合同拦截（零实派）：" + "; ".join(reasons)
    rep = {
        "id": rid or mid,
        "kind": kind or "?",
        "verdict": "BLOCKED",
        "summary": summary,
        "findings": [{"claim": r, "evidence": str(req_path or mid), "severity": "major"} for r in reasons],
        "next": ["按缺项补齐 request.md 权限合同后换新请求键重发"],
        "artifacts": [],
        "gpuh": 0.0,
        "gpuh_status": "zero_not_dispatched",
    }
    ref = str(req_path or "")
    if req_path and req_path.parent.is_dir():
        _atomic(req_path.parent / "reply.json", rep)
        (req_path.parent / "reply.md").write_text(f"# BLOCKED\n\n{summary}\n", encoding="utf-8")
        ref = str(req_path.parent / "reply.md")
    to = msg.get("from") or "monitor"
    try:
        ar_mail.send("gpt", to, f"[GPT回执][{kind or '?'}] {topic or rid or mid} BLOCKED", summary[:3500],
                     refs=[ref] if ref else [], reply_to=mid, push=False, qdir=QUEUE_DIR)
    except ValueError:
        ar_mail.send("gpt", "monitor", f"[GPT回执][{kind or '?'}] {topic or rid or mid} BLOCKED（原收件 {to} 不可达）",
                     summary[:3500], refs=[ref] if ref else [], reply_to=mid, push=False, qdir=QUEUE_DIR)
    try:
        ar_mail.ack("gpt", [mid], note="contract rejected (zero dispatch)", qdir=QUEUE_DIR)
    except (FileNotFoundError, ValueError):
        pass
    def rec_rej(s):
        s["jobs"][mid] = {"request": str(req_path or ""), "sender": to, "subject": msg.get("subject", ""),
                          "status": "done", "verdict": "BLOCKED", "attempts": 0, "rc": 0,
                          "reply_sent": True, "mail_acked": True, "ended": _now(), "note": summary}
    _mutate(rec_rej)


# ---------------------------------------------------------------- tick

def _spawn_via_cim(cmd: list[str]) -> int | None:
    """Spawn a detached Windows process via Win32_Process.Create (escapes Task Scheduler Job Objects)."""
    cmdline = subprocess.list2cmdline(cmd)
    # Build PowerShell single-quoted literal safely
    ps_cmd = cmdline.replace("'", "''")
    ps_cwd = str(Path(__file__).resolve().parent).replace("'", "''")
    script = (
        f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        f"-Arguments @{{CommandLine='{ps_cmd}'; CurrentDirectory='{ps_cwd}'}}; "
        f"if ($r.ReturnValue -eq 0 -and $r.ProcessId -gt 0) {{ Write-Output $r.ProcessId }}"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=0x08000000, timeout=15, text=True,
        ).strip()
        pid = int(out.splitlines()[-1].strip()) if out else 0
        return pid if pid > 0 else None
    except Exception:
        return None


def _spawn(mid: str) -> int:
    attempt = _state()["jobs"][mid]["attempt_id"]
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "run", "--mail", mid, "--attempt", attempt]
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
              env=dict(os.environ, AUTO_RESEARCH_QUEUE_DIR=str(QUEUE_DIR)))
    if os.name == "nt":
        base = 0x00000008 | 0x00000200
        try:
            return subprocess.Popen(cmd, creationflags=base | 0x01000000, **kw).pid
        except OSError as exc:
            cim_pid = _spawn_via_cim(cmd)
            if cim_pid is not None:
                return cim_pid
            try:
                warn_log = QUEUE_DIR / LOGS / "spawn_warnings.log"
                warn_log.parent.mkdir(parents=True, exist_ok=True)
                with warn_log.open("a", encoding="utf-8") as fh:
                    stamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
                    fh.write(f"[{stamp}] mid={mid} breakaway_failed={exc!r} cim_fallback=failed using_base_flags\n")
            except OSError:
                pass
            return subprocess.Popen(cmd, creationflags=base, **kw).pid
    return subprocess.Popen(cmd, start_new_session=True, **kw).pid


def _launch_reserved(mid, attempt, spawn, events):
    try:
        pid = spawn(mid)
        if type(pid) is not int or pid <= 0:
            raise OSError("worker launch did not return a process ID")
    except OSError as exc:
        current = _state()["jobs"][mid]
        if current["attempt_id"] == attempt and current.get("worker_pid") and _runner_alive(current):
            return current["worker_pid"]
        _finish(mid, 127, note=f"Worker launch failed: {exc}",
                expected_attempt=attempt, expected_worker_pid=current.get("worker_pid"))
        events.append(f"SPAWN_FAILED {mid}: {exc}")
        return None
    stamp = _process_stamp(pid)

    def set_pid(state):
        job = state["jobs"][mid]
        if job["status"] == "running" and job["attempt_id"] == attempt:
            job.update(pid=pid, pid_stamp=stamp)
    _mutate(set_pid)
    return pid


def _controller_code_dir(repo_root: Path) -> Path:
    """Resolve tracked controller_v14 code directory, falling back to legacy runtime dir only if needed."""
    tracked = Path(repo_root) / GENERAL_CONTROLLER_DIR
    if (tracked / "general_local.py").is_file():
        return tracked
    legacy = Path(repo_root) / GENERAL_RUNTIME_DIR
    if (legacy / "general_local.py").is_file():
        return legacy
    return tracked


def _local_controller(cfg):
    controller_dir = _controller_code_dir(Path(cfg["repo"]))
    if str(controller_dir) not in sys.path:
        sys.path.insert(0, str(controller_dir))
    from general_local import controller_for
    return controller_for(sys.modules[__name__], cfg)


def _claim_worker(mid, previous):
    pid = os.getpid()
    stamp = _process_stamp(pid)

    def claim(state):
        job = state["jobs"][mid]
        if job["status"] != "running" or job.get("worker_pid") or job["attempt_id"] != previous["attempt_id"]:
            return False
        job.update(worker_pid=pid, worker_stamp=stamp)
        if job.get("local_handoff"):
            job["worker_boot"] = _machine_boot()
        return True
    return _mutate(claim)


def _local_completion(job):
    contract, attempt = job["contract"], job["attempt_id"]
    path = Path(job["request"]).parent / "attempts" / attempt
    if path.resolve() != path or any((path / name).resolve() != path / name
                                    for name in ("reply.json", "last_message.txt")):
        return path, None, None
    reply = _valid_attempt_reply(path, contract, attempt)
    if not reply:
        return path, None, None
    if job.get("resume_mode") and contract.get("allow_write") and (
            not _is_finite_number(reply.get("gpuh")) or float(reply["gpuh"]) < 0):
        return path, None, None
    record = dict(rc=0, request=contract["id"], attempt=attempt, evidence_digest=contract["evidence_digest"],
                  recovery_generation=job.get("recovery_generation"),
                  reply_sha256=hashlib.sha256(json.dumps(
                      reply, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest())
    return path, reply, record


def _record_local_completion(job):
    path, _, completion = _local_completion(job)
    journal = path / "host-completion.json"
    if completion and journal.resolve() == journal:
        _atomic(journal, completion)


def _recover_completed_local(job):
    try:
        path, reply, completion = _local_completion(job)
        journal = path / "host-completion.json"
        if not completion or journal.resolve() != journal:
            return None
        recorded = json.loads(journal.read_bytes())
        return reply if recorded == completion else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _set_recovery_pending(mid, previous, reason, *, confirmed_boot=None):
    def park(state):
        job = state["jobs"].get(mid)
        rid = previous["contract"]["id"]
        row = state["by_request_key"].get(rid)
        if (not job or not row or job.get("attempt_id") != previous["attempt_id"]
                or job.get("status") != previous["status"] or row.get("status") != previous["status"]
                or row.get("primary_mail") != mid or row.get("attempt_id") != previous["attempt_id"]
                or job.get("worker_pid") != previous.get("worker_pid")
                or job.get("recovery_generation") != previous.get("recovery_generation")):
            return False
        job.update(status="recovery_pending", pid=None, worker_pid=None, note=reason)
        if confirmed_boot:
            job["boot_recovery"] = dict(attempt=previous["attempt_id"], observed=confirmed_boot,
                                        previous=previous.get("worker_boot") or previous.get("reserved_boot"),
                                        process_stamp=previous.get("worker_stamp") or previous.get("pid_stamp"))
        row.update(status="recovery_pending", note=reason)
        return True
    return _mutate(park)


def _set_local_readonly_retry(mid, previous, rc, reason, delay_s=10):
    def park_retry(state):
        job = state["jobs"].get(mid)
        rid = previous["contract"]["id"]
        row = state["by_request_key"].get(rid)
        if (not job or not row or job.get("attempt_id") != previous["attempt_id"]
                or job.get("status") != previous["status"] or row.get("status") != previous["status"]
                or row.get("primary_mail") != mid or row.get("attempt_id") != previous["attempt_id"]
                or job.get("worker_pid") != previous.get("worker_pid")
                or job.get("recovery_generation") != previous.get("recovery_generation")):
            return False
        retries = int(job.get("local_transient_retries") or 0) + 1
        note = f"Auto-retrying readonly local transient exit (rc={rc}, retry {retries}/2): {reason}"
        job.update(
            status="local_retry",
            pid=None,
            worker_pid=None,
            rc=rc,
            local_transient_retries=retries,
            not_before=_now() + max(0, int(delay_s)),
            note=note,
        )
        row.update(status="local_retry", note=note)
        return True
    return _mutate(park_retry)


def _finish_local(mid, job, rc, reason=None, *, expected_worker_pid=_UNSET_CAS):
    req = Path(job["request"])
    contract = job["contract"]
    attempt = req.parent / "attempts" / job["attempt_id"]
    cas_wpid = job.get("worker_pid") if expected_worker_pid is _UNSET_CAS else expected_worker_pid
    _, rep, _ = _local_completion(job) if rc == 0 else (None, None, None)
    if rep is None:
        reason = reason or f"Original local attempt exited without a verified reply (rc={rc}); see {LOGS}/{mid}.log"
        if job.get("resume_mode"):
            _set_recovery_pending(mid, job, reason)
            return
        is_readonly_transient = (
            contract.get("allow_write") is not True
            and contract.get("allow_gpu") is not True
            and rc != 0
            and rc != CLI_START_TRANSIENT
            and int(job.get("local_transient_retries") or 0) < 2
        )
        if is_readonly_transient:
            delay_s = 10
            try:
                info = load_config_info()
                if info.get("ok"):
                    delay_s = int(info["config"].get("local_readonly_retry_delay_s", 10))
            except Exception:
                delay_s = 10
            # Never fall through to _release_slot if CAS fails (another worker already claimed or moved this job).
            _set_local_readonly_retry(mid, job, rc, reason, delay_s=delay_s)
            return
        _release_slot(mid, job, rc, "reconcile_needed", note=reason + "。保留原键待对账。",
                      verdict="BLOCKED", expected_worker_pid=cas_wpid)
        return
    # Verify worker CAS BEFORE publishing parent reply.json so a stale worker can never overwrite a live attempt's receipt.
    live_job = _state()["jobs"].get(mid)
    if (not live_job or live_job.get("status") != job["status"]
            or live_job.get("attempt_id") != job["attempt_id"]
            or live_job.get("worker_pid") != cas_wpid
            or live_job.get("recovery_generation") != job.get("recovery_generation")):
        return
    try:
        sha = _publish_reply(req, attempt, rep)
    except (OSError, ValueError) as exc:
        if _recover_completed_local(job):
            _set_recovery_pending(mid, job, f"Original receipt awaits publication: {exc}")
            return
        _release_slot(mid, job, rc, "reconcile_needed", note=f"Original local reply could not be promoted: {exc}",
                      expected_worker_pid=cas_wpid)
        return
    raw_gpuh = rep.get("gpuh")
    safe_gpuh = float(raw_gpuh) if _is_finite_number(raw_gpuh) and float(raw_gpuh) >= 0.0 else None
    _release_slot(mid, job, rc, "done", verdict=rep["verdict"], actual_gpuh=safe_gpuh,
                  reply_sha256=sha, expected_worker_pid=cas_wpid)


_PS_ENCODING_RE = re.compile(
    r"(?i)^(?:try\s*\{\s*)?\[Console\]::OutputEncoding\s*=\s*"
    r"(?:\[(?:System\.)?Text\.UTF8Encoding\]::new\(\$false\)|\[System\.Text\.Encoding\]::UTF8)"
    r"(?:\s*\}\s*catch\s*\{\s*\})?$"
)
_PS_SET_LOC_RE = re.compile(
    r"""(?i)^Set-Location\s+(?:"[A-Za-z0-9_./:\\ -]+"|'[A-Za-z0-9_./:\\ -]+'|[A-Za-z0-9_./:\\-]+)$"""
)
_PS_ASSIGN_RE = re.compile(r"(?i)^\$(?P<env>env:)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rhs>.+)$")
_PS_RESOLVE_PATH_RE = re.compile(
    r"""(?i)^\$\(Resolve-Path\s+(?:"[^"`><|&;]+"|'[^'`><|&;]+'|[A-Za-z0-9_./:\\$-]+)\)$"""
)
_PS_VAR_REPLACE_RE = re.compile(
    r"""(?i)^\$[A-Za-z_][A-Za-z0-9_]*\.Replace\(\s*(?:'[^']*'|"[^"$`]+")\s*,\s*(?:'[^']*'|"[^"$`]+")\s*\)$"""
)
_PS_VAR_REF_RE = re.compile(r"(?i)^\$(?:env:)?[A-Za-z_][A-Za-z0-9_]*$")
_PS_READ_JSON_RE = re.compile(
    r"""(?i)^\$[A-Za-z_][A-Za-z0-9_]*\s*=\s*Get-Content\s+(?:-(?:Raw|Encoding\s+[A-Za-z0-9_-]+)\s+)*"""
    r"""(?P<path>"[^"`><|&;]+"|'[^'`><|&;]+')\s*\|\s*ConvertFrom-Json$"""
)
_PS_VAR_INTERP_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def _unwrap_ps_command(command: str) -> str:
    """Unwrap an outer `powershell(.exe) ... -Command <payload>` invocation safely."""
    text = command.strip()
    if "powershell" in text.lower() and "-command" in text.lower():
        try:
            parts = shlex.split(text, posix=True)
        except ValueError:
            parts = []
        if len(parts) >= 3 and Path(parts[0]).name.lower() in {"powershell", "powershell.exe"}:
            i = 1
            safe_flags = True
            while i < len(parts) - 2:
                flag = parts[i].lower()
                if flag in {"-noprofile", "-noninteractive", "-nologo"}:
                    i += 1
                elif flag == "-executionpolicy" and i + 1 < len(parts) - 2:
                    i += 2
                else:
                    safe_flags = False
                    break
            if safe_flags and i == len(parts) - 2 and parts[i].lower() == "-command":
                return parts[-1]
        shell = re.fullmatch(
            r'(?is)"[^"]*powershell(?:\.exe)?"\s+(?:-(?:NoProfile|NonInteractive|NoLogo)\s+)*-Command\s+([\'"])(.*)\1',
            text,
        )
        if shell:
            return shell[2]
    return text


def _split_ps_tokens(text: str, delimiters: set[str]) -> list[str] | None:
    """Split PowerShell text on top-level delimiters while respecting quotes and nested $(...) subexpressions."""
    tokens: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    # Stack of (subexpr_in_single, subexpr_in_double) for nested $(...) inside double quotes.
    subexpr_quotes: list[list[bool]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if subexpr_quotes:
            sq, dq = subexpr_quotes[-1]
            if sq:
                buf.append(ch)
                if ch == "'":
                    if i + 1 < n and text[i + 1] == "'":
                        buf.append(text[i + 1])
                        i += 2
                        continue
                    subexpr_quotes[-1][0] = False
                i += 1
                continue
            if dq:
                buf.append(ch)
                if ch == '"':
                    subexpr_quotes[-1][1] = False
                i += 1
                continue
            if ch == "'":
                subexpr_quotes[-1][0] = True
                buf.append(ch)
                i += 1
                continue
            if ch == '"':
                subexpr_quotes[-1][1] = True
                buf.append(ch)
                i += 1
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                subexpr_quotes.append([False, False])
                buf.append("$(")
                i += 2
                continue
            if ch == ")":
                subexpr_quotes.pop()
                buf.append(ch)
                i += 1
                continue
            buf.append(ch)
            i += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    buf.append(text[i + 1])
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                subexpr_quotes.append([False, False])
                buf.append("$(")
                i += 2
                continue
            if ch == '"':
                in_double = False
            buf.append(ch)
            i += 1
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch in delimiters:
            part = "".join(buf).strip()
            if part:
                tokens.append(part)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if in_single or in_double or subexpr_quotes:
        return None
    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def _expand_ps_vars(value: str, env_vars: dict[str, str]) -> str | None:
    """Single-pass expansion of known static $var / ${var} references."""
    missing = False

    def repl(match: re.Match[str]) -> str:
        nonlocal missing
        key = (match.group(1) or match.group(2) or "").lower()
        if key not in env_vars:
            missing = True
            return match.group(0)
        return env_vars[key]

    expanded = _PS_VAR_INTERP_RE.sub(repl, value)
    return None if missing or "$" in expanded else expanded


def _validate_ps_double_quoted(raw: str) -> tuple[bool, bool]:
    """Check a double-quoted PowerShell literal; returns (is_safe, has_subexpr)."""
    if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
        return False, False
    inner = raw[1:-1]
    if any(bad in inner for bad in ("`", ">", "<", "|", "&")):
        return False, False
    has_subexpr = False
    i = 0
    n = len(inner)
    while i < n:
        if inner[i] == "$" and i + 1 < n and inner[i + 1] == "(":
            has_subexpr = True
            depth = 1
            j = i + 2
            in_s = False
            in_d = False
            while j < n and depth > 0:
                c = inner[j]
                if in_s:
                    if c == "'":
                        in_s = False
                elif in_d:
                    if c == '"':
                        in_d = False
                elif c == "'":
                    in_s = True
                elif c == '"':
                    in_d = True
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                return False, True
            sub = inner[i:j]
            if not _PS_RESOLVE_PATH_RE.fullmatch(sub):
                return False, True
            i = j
            continue
        if inner[i] == '"':
            return False, has_subexpr
        i += 1
    return True, has_subexpr


def _parse_safe_ps_preamble(stmt: str, env_vars: dict[str, str]) -> bool:
    """Validate a single side-effect-free PowerShell preamble statement and record static string vars."""
    s = stmt.strip()
    if not s or any(bad in s for bad in ("`", ">", "<", "&")):
        return False
    m_json = _PS_READ_JSON_RE.fullmatch(s)
    if m_json:
        raw_path = m_json.group("path")
        if raw_path.startswith('"'):
            ok_q, _ = _validate_ps_double_quoted(raw_path)
            return ok_q
        return True
    if "|" in s:
        return False
    if _PS_ENCODING_RE.fullmatch(s) or _PS_SET_LOC_RE.fullmatch(s):
        return True
    assign = _PS_ASSIGN_RE.fullmatch(s)
    if not assign:
        return False
    parts = _split_ps_tokens(assign.group("rhs").strip(), {"+"})
    if not parts:
        return False
    static_pieces: list[str] | None = []
    for atom in parts:
        if len(atom) >= 2 and atom[0] == "'" and atom[-1] == "'" and "'" not in atom[1:-1]:
            if static_pieces is not None:
                static_pieces.append(atom[1:-1])
            continue
        if len(atom) >= 2 and atom[0] == '"' and atom[-1] == '"':
            ok, has_sub = _validate_ps_double_quoted(atom)
            if not ok:
                return False
            if has_sub:
                static_pieces = None
            elif static_pieces is not None:
                expanded = _expand_ps_vars(atom[1:-1], env_vars)
                if expanded is None:
                    static_pieces = None
                else:
                    static_pieces.append(expanded)
            continue
        if _PS_VAR_REF_RE.fullmatch(atom):
            static_pieces = None
            continue
        if _PS_VAR_REPLACE_RE.fullmatch(atom):
            static_pieces = None
            continue
        return False
    if not assign.group("env") and static_pieces is not None:
        env_vars[assign.group("name").lower()] = "".join(static_pieces)
    return True


def _gpu_wait_id(command):
    """Recognize a standalone queue wait, optionally wrapped by PowerShell with read-only preamble."""
    if not isinstance(command, str):
        return None
    script_body = _unwrap_ps_command(command)
    stmts = _split_ps_statements(script_body)
    if not stmts:
        return None
    env_vars: dict[str, str] = {}
    for preamble in stmts[:-1]:
        if not _parse_safe_ps_preamble(preamble, env_vars):
            return None
    last_stmt = stmts[-1].strip()
    if any(bad in last_stmt for bad in ("`", ">", "<", "&&", "||", ";", "$(")):
        return None
    match = re.fullmatch(
        r'''(?ix)(?:&\s+)?(?:"[^"]*python(?:\.exe)?"|'[^']*python(?:\.exe)?'|\S*python(?:\.exe)?)
        (?:\s+-B)?(?:\s+-X\s+utf8)?\s+(?P<script>"[^"]+"|'[^']+'|\S+)
        \s+wait\s+--id\s+(?P<id>T\d+)(?:\s+--(?:timeout|interval)\s+\d+){0,2}
        (?:\s*\|\s*Select-Object\s+-Last\s+\d+)?''',
        last_stmt,
    )
    if not match:
        return None
    raw_script = match["script"]
    if len(raw_script) >= 2 and raw_script[0] == "'" and raw_script[-1] == "'":
        expanded_script = raw_script[1:-1]
    else:
        unquoted = raw_script[1:-1] if (len(raw_script) >= 2 and raw_script[0] == '"' and raw_script[-1] == '"') else raw_script
        if "$" in unquoted:
            expanded_script = _expand_ps_vars(unquoted, env_vars)
            if expanded_script is None:
                return None
        else:
            expanded_script = unquoted
    script = Path(expanded_script)
    if not script.is_absolute() or script.resolve() != (QUEUE_DIR / "gpu_queue.py").resolve():
        return None
    return match["id"].upper()


def _split_ps_statements(script: str) -> list[str] | None:
    return _split_ps_tokens(script, {"\r", "\n", ";"})


def _pending_gpu_wait(path, attempt_id):
    """Read every event in the current invocation using bounded memory."""
    if path.resolve() != path or not path.is_file():
        return None
    active = {}
    matched_attempt = False
    with path.open("rb") as stream:
        marker = b"\n=== "
        end = stream.seek(0, os.SEEK_END)
        start = end
        overlap = b""
        while start:
            stop = start
            start = max(0, stop - 512 * 1024)
            stream.seek(start)
            block = stream.read(stop - start) + overlap
            index = block.rfind(marker)
            if index >= 0:
                start += index + 1
                break
            overlap = block[:len(marker) - 1]
        stream.seek(start)
        for line in stream:
            if not line.endswith(b"\n"):
                return None
            if line.startswith(b"=== "):
                matched_attempt = f" ({attempt_id}) profile=".encode() in line
                active.clear()
                continue
            if not matched_attempt or not line.startswith(b"{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                return None
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            item = event.get("item")
            if kind in {"turn.failed", "turn.completed"}:
                active.clear()
            elif isinstance(item, dict) and isinstance(item.get("id"), str):
                if kind == "item.started":
                    active[item["id"]] = _gpu_wait_id(item.get("command")) if item.get("type") == "command_execution" else None
                elif kind == "item.completed":
                    active.pop(item["id"], None)
    if matched_attempt and len(active) == 1:
        return next(iter(active.values()))
    return None


def _verified_gpu_wait_count(writes) -> int:
    """Count distinct (topic, request_id) local write jobs currently blocked on a verified remote GPU wait."""
    path = QUEUE_DIR / "gpu_tasks.json"
    verified: set[tuple[str, str]] = set()
    try:
        rows = json.loads(path.read_bytes())["tasks"]
        if not isinstance(rows, list):
            return 0
        for job in writes:
            contract = job["contract"]
            rid = contract.get("id", "")
            topic = contract.get("topic", "")
            attempt = job.get("attempt_id", "")
            if (not job.get("local_handoff") or contract.get("allow_gpu") is not True
                    or not re.fullmatch(r"NV\d+-\d{2,}", topic)
                    or not re.fullmatch(re.escape(topic) + r"-general-execution-\d{4,}-[a-f0-9]{10}", rid)
                    or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", attempt)
                    or not _runner_alive(job)):
                continue
            if (topic, rid) in verified:
                continue
            candidates = [row for row in rows if row.get("status") in {"pending", "running"}
                          and (row.get("lane"), row.get("topic"), row.get("argv_task")) == ("gpt", topic, rid)]
            if len(candidates) != 1 or candidates[0].get("reconcile_needed"):
                continue
            wait_id = _pending_gpu_wait(QUEUE_DIR / LOGS / f"local-{rid}.log", attempt)
            if wait_id and candidates[0].get("id") == wait_id:
                verified.add((topic, rid))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 0
    return len(verified)


def _has_verified_gpu_wait(writes):
    return _verified_gpu_wait_count(writes) > 0


def _can_dispatch(contract, running_jobs, cfg, *, local=False):
    if len(running_jobs) >= int(cfg["max_parallel"]):
        return False
    if os.name == "nt" and contract["allow_write"]:
        writes = [job for job in running_jobs if job["contract"]["allow_write"]]
        limit = int(cfg["windows_write_parallel"])
        if len(writes) >= limit:
            if not local:
                return False
            verified_waits = _verified_gpu_wait_count(writes)
            if len(writes) - verified_waits >= limit:
                return False
        if not local and any(not job.get("local_handoff") for job in writes):
            return False
        return not any(_now() - job.get("started", 0) < float(cfg["windows_write_stagger_s"]) for job in writes)
    return True


def _continue_local_recovery(mid, previous, cfg, spawn, events, boot):
    """Advance one original local attempt on the existing Bridge tick."""
    import_path = _controller_code_dir(Path(cfg["repo"])) / "general_local.py"
    if not import_path.is_file():
        return
    contract, attempt = previous["contract"], previous["attempt_id"]
    topic, rid = contract["topic"], contract["id"]
    if mid != "local-" + rid:
        return
    controller = _local_controller(cfg)
    import general_local

    area = controller.path(topic)
    launch = False
    try:
        with general_local.lock(area / ".lock"):
            if (area / general_local.RESULT).exists() or (area / general_local.REOPEN_TX).exists():
                return
            scoped_state = general_local.read_state(area)
            rec = scoped_state["requests"][rid]
            if rec.get("local_handoff") != previous.get("local_handoff") or rec["contract"] != contract:
                return
            row = _state()["by_request_key"].get(rid, {})
            if (row.get("primary_mail") != mid or row.get("attempt_id") != attempt
                    or row.get("status") != previous["status"]
                    or row.get("local_handoff") != previous["local_handoff"]
                    or row.get("evidence_digest") != contract["evidence_digest"]):
                return
            if previous["status"] == "running" and _runner_alive(previous):
                return
            recovered_reply = _recover_completed_local(previous)
            if recovered_reply:
                general_local.validate_recovery(controller, area, scoped_state, rec, previous, receipt_only=True)
                _finish_local(mid, previous, 0)
                events.append(f"LOCAL_RECEIPT_RECOVERED {rid} {attempt}")
                return
            if previous["status"] == "running":
                if not _interrupted_by_boot(previous, boot):
                    if previous.get("resume_mode"):
                        _set_recovery_pending(mid, previous, "Recovered worker was lost within its boot")
                    else:
                        _finish(mid, -1, expected_attempt=previous["attempt_id"],
                                expected_worker_pid=previous.get("worker_pid"))
                        events.append(f"RUNNER_LOST {mid}")
                    return
                if not _set_recovery_pending(mid, previous, "Waiting to verify the original attempt after reboot",
                                             confirmed_boot=boot):
                    return
                previous = _state()["jobs"][mid]
            proof = previous.get("boot_recovery", {})
            if proof.get("attempt") != attempt or not proof.get("observed"):
                return
            prior_boot = previous.get("resume_boot") or {}
            if not boot.get("id") and not boot.get("filetime"):
                return
            if prior_boot and (prior_boot.get("id") == boot.get("id") if boot.get("id")
                               else prior_boot.get("filetime") == boot.get("filetime")):
                return
            verified = general_local.validate_recovery(controller, area, scoped_state, rec, previous)

            def reserve(state):
                job = state["jobs"].get(mid)
                row = state["by_request_key"].get(rid)
                running = [item for item in state["jobs"].values() if item["status"] == "running"]
                if (not job or not row or job != previous or job["status"] != "recovery_pending"
                        or row.get("status") != "recovery_pending" or row.get("primary_mail") != mid
                        or row.get("attempt_id") != attempt or row.get("local_handoff") != job["local_handoff"]
                        or row.get("evidence_digest") != contract["evidence_digest"]
                        or any(item["contract"]["topic"] == topic for item in running)
                        or not _can_dispatch(contract, running, cfg, local=True)):
                    return False
                job.update(status="running", pid=-1, worker_pid=None, reserved_boot=boot,
                           worker_boot=None, started=_now(), resume_boot=boot,
                           resume_mode=verified["mode"], recovery_generation=int(job.get("recovery_generation") or 0) + 1)
                row.update(status="running", note="Resuming the same original attempt after reboot")
                return True

            launch = _mutate(reserve)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
        current = _state()["jobs"].get(mid, {})
        if current.get("status") == "recovery_pending" and current.get("note") != str(exc):
            _set_recovery_pending(mid, current, str(exc))
            events.append(f"LOCAL_RECOVERY_WAIT {rid}: {exc}")
    if launch:
        pid = _launch_reserved(mid, attempt, spawn, events)
        if pid is not None:
            events.append(f"LOCAL_RESUMED {rid} {attempt} pid={pid}")


def _dispatch_local_readonly_retry(mid, previous, cfg, spawn, events, boot):
    """Re-dispatch a readonly local plan/accept attempt after a transient process crash (max 2 retries)."""
    contract = previous.get("contract") or {}
    if contract.get("allow_write") is True or contract.get("allow_gpu") is True:
        return
    import_path = _controller_code_dir(Path(cfg["repo"])) / "general_local.py"
    if not import_path.is_file():
        return
    topic, rid = contract.get("topic", ""), contract.get("id", "")
    if not topic or not rid or mid != "local-" + rid:
        return
    controller = _local_controller(cfg)
    import general_local

    area = controller.path(topic)
    new_attempt = None
    try:
        with general_local.lock(area / ".lock"):
            if (area / general_local.REOPEN_TX).exists():
                return
            if (area / general_local.RESULT).exists():
                _release_slot(mid, previous, previous.get("rc", -1), "expired",
                              note="Topic already closed with codex_result.json; cleared stale local_retry",
                              verdict="BLOCKED", expected_worker_pid=previous.get("worker_pid"))
                return
            scoped_state = general_local.read_state(area)
            rec = scoped_state["requests"].get(rid)
            if not rec or rec.get("local_handoff") != previous.get("local_handoff") or rec["contract"] != contract:
                return
            if general_local.stopped(area, topic) and rec.get("role") != "accept":
                _release_slot(mid, previous, previous.get("rc", -1), "reconcile_needed",
                              note="Topic stopped before readonly local retry", verdict="BLOCKED",
                              expected_worker_pid=previous.get("worker_pid"))
                return
            # If the handoff/request deadline already expired during backoff, close both Bridge indexes as expired
            # immediately (even before not_before elapses) so no stale local_retry lingers after advance() writes expired.
            try:
                handoff_due = general_local.read_object((area / general_local.HANDOFF).read_bytes()).get("due")
                if handoff_due and general_local.utc_stamp(handoff_due) <= _dt.datetime.now(_dt.timezone.utc):
                    _release_slot(mid, previous, previous.get("rc", -1), "expired",
                                  note="Deadline reached during readonly local retry; closed as expired",
                                  verdict="BLOCKED", expected_worker_pid=previous.get("worker_pid"))
                    events.append(f"LOCAL_READONLY_RETRY_EXPIRED {rid}")
                    return
            except (OSError, ValueError):
                pass
            if _now() < previous.get("not_before", 0):
                return
            try:
                general_local.validate_request(controller, area, scoped_state, rec)
            except general_local.OriginUnavailable as wait_exc:
                # Temporary direction rotation / rebind wait: keep local_retry pending without escalating to reconcile_needed.
                events.append(f"LOCAL_READONLY_RETRY_WAIT {rid}: {wait_exc}")
                return
            except ValueError as val_exc:
                _release_slot(mid, previous, previous.get("rc", -1), "reconcile_needed",
                              note=f"Readonly local retry aborted (permanent validation error): {val_exc}",
                              verdict="BLOCKED", expected_worker_pid=previous.get("worker_pid"))
                events.append(f"LOCAL_READONLY_RETRY_ABORTED {rid}: {val_exc}")
                return

            def reserve(state):
                nonlocal new_attempt
                job = state["jobs"].get(mid)
                row = state["by_request_key"].get(rid)
                running = [item for item in state["jobs"].values() if item["status"] == "running"]
                if (not job or not row or job != previous or job.get("status") != "local_retry"
                        or row.get("status") != "local_retry" or row.get("primary_mail") != mid
                        or row.get("attempt_id") != previous["attempt_id"]
                        or row.get("local_handoff") != job.get("local_handoff")
                        or row.get("evidence_digest") != contract.get("evidence_digest")
                        or any(item["contract"]["topic"] == topic for item in running)
                        or not _can_dispatch(contract, running, cfg, local=True)):
                    return False
                next_att_num = int(job.get("attempts") or 1) + 1
                cand_attempt = f"a{next_att_num}_{uuid.uuid4().hex[:8]}"
                job.update(
                    status="running",
                    attempts=next_att_num,
                    attempt_id=cand_attempt,
                    pid=-1,
                    worker_pid=None,
                    worker_claim_required=True,
                    reserved_boot=boot,
                    worker_boot=None,
                    started=_now(),
                    note=f"Retrying readonly local attempt ({job.get('local_transient_retries', 1)}/2)",
                )
                job.pop("not_before", None)
                row.update(
                    status="running",
                    attempt_id=cand_attempt,
                    note=job["note"],
                )
                new_attempt = cand_attempt
                return True

            if not _mutate(reserve):
                new_attempt = None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
        events.append(f"LOCAL_READONLY_RETRY_WAIT {rid}: {exc}")
        return
    if new_attempt:
        pid = _launch_reserved(mid, new_attempt, spawn, events)
        if pid is not None:
            events.append(f"LOCAL_READONLY_RETRY {rid} {new_attempt} pid={pid}")


def _local_topic_queue_key(topic_dir: Path) -> tuple[float, str]:
    """Deterministic FIFO key for local topics: oldest pending request mtime first, then topic name."""
    pending_mtimes: list[float] = []
    state_path = topic_dir / "state.json"
    try:
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(state, dict):
                rids: list[str] = []
                for field in ("pending_plan", "pending_acceptance"):
                    rid = state.get(field)
                    if isinstance(rid, str) and rid:
                        rids.append(rid)
                batch = state.get("batch")
                if isinstance(batch, dict) and isinstance(batch.get("items"), dict):
                    for item in batch["items"].values():
                        if isinstance(item, dict) and item.get("status") == "requested":
                            rid = item.get("request")
                            if isinstance(rid, str) and rid:
                                rids.append(rid)
                for rid in rids:
                    req_dir = topic_dir / "bridge" / rid
                    for fname in ("request.md", "input.json"):
                        cand = req_dir / fname
                        if cand.is_file():
                            pending_mtimes.append(cand.stat().st_mtime)
                            break
    except (OSError, ValueError, TypeError):
        pass
    if pending_mtimes:
        return (min(pending_mtimes), topic_dir.name)
    for fallback_name in ("state.json", "handoff_tx.json", "codex_handoff.json"):
        cand = topic_dir / fallback_name
        try:
            if cand.is_file():
                return (cand.stat().st_mtime, topic_dir.name)
        except OSError:
            continue
    return (float("inf"), topic_dir.name)


def _advance_local(cfg, spawn, events, only=None):
    repo_root = Path(cfg["repo"])
    controller_dir = _controller_code_dir(repo_root)
    if not (controller_dir / "general_local.py").is_file():
        return
    runtime_dir = repo_root / GENERAL_RUNTIME_DIR
    gen_dir = runtime_dir / "general"
    if only:
        topic_dirs = [gen_dir / only] if any(
            (gen_dir / only / name).is_file() for name in ("codex_handoff.json", "handoff_tx.json")
        ) else []
    else:
        seen_dirs: dict[str, Path] = {}
        for pattern in ("*/codex_handoff.json", "*/handoff_tx.json"):
            for marker in sorted(gen_dir.glob(pattern)):
                if marker.is_file():
                    seen_dirs.setdefault(marker.parent.name, marker.parent)
        topic_dirs = sorted(seen_dirs.values(), key=_local_topic_queue_key)
    if not topic_dirs:
        return
    controller = _local_controller(cfg)
    import general_local

    def enqueue(ctl, area, state, rec):
        current = _state()
        active = [job for job in current["jobs"].values() if job["status"] == "running"]
        contract, rid = rec["contract"], rec["id"]
        if rid in current["by_request_key"] or not _can_dispatch(contract, active, cfg, local=True):
            return
        if any(job["contract"]["topic"] == contract["topic"] for job in active):
            return
        req = general_local.validate_request(ctl, area, state, rec)
        attempt = "a1_" + uuid.uuid4().hex[:8]
        mid = "local-" + rid

        def start(bridge_state):
            if rid in bridge_state["by_request_key"] or mid in bridge_state["jobs"]:
                return False
            running = [job for job in bridge_state["jobs"].values() if job["status"] == "running"]
            if (not _can_dispatch(contract, running, cfg, local=True)
                    or any(job["contract"]["topic"] == contract["topic"] for job in running)):
                return False
            bridge_state["jobs"][mid] = dict(request=str(req), sender="codex-local", subject=rid,
                                             local_handoff=state["local_handoff"], status="running", attempts=1,
                                             attempt_id=attempt, contract=contract, started=_now(), pid=-1,
                                             worker_claim_required=True, reserved_boot=_machine_boot())
            bridge_state["by_request_key"][rid] = dict(primary_mail=mid, topic=contract["topic"],
                kind=contract["kind"], evidence_digest=contract["evidence_digest"], budget_gpuh=contract["budget_gpuh"],
                local_handoff=state["local_handoff"], status="running", attempt_id=attempt)
            return True
        if not _mutate(start):
            return
        pid = _launch_reserved(mid, attempt, spawn, events)
        if pid is not None:
            events.append(f"LOCAL_STARTED {rid} pid={pid}")

    for topic_dir in topic_dirs:
        if not any((topic_dir / name).is_file() for name in ("codex_handoff.json", "handoff_tx.json")):
            continue
        try:
            general_local.advance(controller, topic_dir.name, enqueue)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, subprocess.SubprocessError) as exc:
            events.append(f"LOCAL_WAIT {topic_dir.name}: {exc}")


def _kick_local(topic):
    del topic  # Advance all local topics in FIFO order so a finishing topic cannot self-monopolize write slots.
    with _lock("gpt_bridge.lock", blocking=False) as got:
        if got:
            info = load_config_info()
            if not info["ok"] or info["status"] == "disabled":
                return
            events = []
            _advance_local(info["config"], _spawn, events)
            for event in events:
                print(event, flush=True)


def _legacy_general_retry_needs_reconcile(mid, job):
    """Detect a previously attempted start in the current original execution only."""
    contract = job.get("contract", {})
    rid = contract.get("id", "")
    if (job.get("local_handoff") or not contract.get("allow_write")
            or not re.fullmatch(r"NV\d+-\d{2,}-general-execution-\d{4,}-[a-f0-9]{10}", rid)):
        return False
    request = Path(job["request"])
    if (request.parent / "start.json").exists() or job.get("rc") in {-1, -9, -10, -11, -1073741510, 3221225786}:
        return True
    attempt = job.get("attempt_id")
    try:
        with (QUEUE_DIR / LOGS / f"{mid}.log").open(encoding="utf-8", errors="replace") as log:
            current = False
            for line in log:
                if line.startswith("=== "):
                    current = f"({attempt}) profile=" in line
                if not current or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                item = row.get("item") if isinstance(row, dict) else None
                if isinstance(item, dict) and item.get("type") == "command_execution":
                    command = str(item.get("command") or "")
                    if re.search(r"general\.py\b[^\r\n]*\bstart\b", command, re.I):
                        return True
    except OSError:
        return False
    return False


def tick(spawn=_spawn) -> list[str]:
    cfg_info = load_config_info()
    events: list[str] = []
    if not cfg_info["ok"]:
        _atomic(QUEUE_DIR / HEARTBEAT_FILE, dict(at=_now(), pid=os.getpid(), status="config_error",
                                                 warning=cfg_info["warning"], running=0, events=["CONFIG_CORRUPT"]))
        return [f"CONFIG_CORRUPT {cfg_info['warning']}"]
    if cfg_info["status"] == "disabled":
        _atomic(QUEUE_DIR / HEARTBEAT_FILE, dict(at=_now(), pid=os.getpid(), status="disabled",
                                                 warning=cfg_info["warning"], running=0, events=["DISABLED"]))
        return ["DISABLED"]
    cfg = cfg_info["config"]

    try:
        mails = ar_mail.inbox("gpt", qdir=QUEUE_DIR)
    except Exception as exc:  # noqa: BLE001
        mails = []
        events.append(f"INBOX_ERR {type(exc).__name__}: {exc}")

    st = _state()
    jobs = st["jobs"]
    boot = _machine_boot()
    # 1) Complete interrupted post-reply ack or recover lost runners
    for mid, j in list(jobs.items()):
        if j.get("status") == "done" and not j.get("local_handoff") and not j.get("mail_acked"):
            try:
                _deliver_done(mid)
            except (OSError, RuntimeError, ValueError) as exc:
                events.append(f"MAIL_WAIT {mid}: {exc}")
        elif (j.get("status") == "running" and not _runner_alive(j)
              and _now() - j.get("started", 0) > 60):
            if j.get("local_handoff"):
                _continue_local_recovery(mid, j, cfg, spawn, events, boot)
            else:
                _finish(mid, -1, expected_attempt=j.get("attempt_id"), expected_worker_pid=j.get("worker_pid"))
                events.append(f"RUNNER_LOST {mid}")
        elif j.get("status") == "recovery_pending" and j.get("local_handoff"):
            _continue_local_recovery(mid, j, cfg, spawn, events, boot)
        elif j.get("status") == "local_retry" and j.get("local_handoff"):
            _dispatch_local_readonly_retry(mid, j, cfg, spawn, events, boot)
        elif j.get("status") == "retry" and _legacy_general_retry_needs_reconcile(mid, j):
            def hold_retry(state):
                job = state["jobs"][mid]
                if job["status"] != "retry" or job["attempt_id"] != j["attempt_id"]:
                    return
                reason = "Original general start was attempted or its worker was interrupted; no redispatch"
                job.update(status="reconcile_needed", pid=None, note=reason)
                request = state["by_request_key"].get(job["contract"]["id"])
                if request and request.get("primary_mail") == mid:
                    request.update(status="reconcile_needed", note=reason)
            _mutate(hold_retry)
            events.append(f"LEGACY_START_RECONCILE {mid}")

    st = _state()
    jobs = st["jobs"]
    by_rk = st["by_request_key"]
    running_jobs = [j for j in jobs.values() if j["status"] == "running"]

    for m in mails:
        if m.get("corrupt") or not is_request(m):
            continue
        mid = m["id"]
        j = jobs.get(mid)
        if j:
            if j["status"] in ("running", "done", "reconcile_needed"):
                continue
            if j["status"] == "retry" and _now() < j.get("not_before", 0):
                continue
        if len(running_jobs) >= int(cfg["max_parallel"]):
            break

        req = _request_path(m)
        if not req or not req.is_file():
            _reject_before_spawn(mid, m, req, "", "?", "", [f"request.md missing: {req}"])
            events.append(f"MISSING_REQUEST {mid}")
            continue

        try:
            parsed = parse_request(req)
        except (OSError, ValueError) as exc:
            _reject_before_spawn(mid, m, req, "", "?", "", [f"request.md unreadable: {exc}"])
            events.append(f"BAD_REQUEST {mid}")
            continue
        if parsed["meta"].get("local_handoff"):
            try:
                ar_mail.ack("gpt", [mid], note="local handoff does not accept mailbox delivery", qdir=QUEUE_DIR)
            except (FileNotFoundError, ValueError):
                pass
            events.append(f"LOCAL_MAIL_IGNORED {mid}")
            continue

        ok_c, errs_c, contract = validate_contract(req, parsed, m, cfg, st)
        if not ok_c:
            _reject_before_spawn(mid, m, req, contract["id"], contract["kind"], contract["topic"], errs_c)
            events.append(f"CONTRACT_BLOCKED {mid}")
            continue
        if not _can_dispatch(contract, running_jobs, cfg):
            continue

        # P0-09: business request key deduplication across duplicate mails
        rid = contract["id"]
        prev_rk = by_rk.get(rid)
        if prev_rk and prev_rk.get("primary_mail") != mid and prev_rk.get("evidence_digest") == contract["evidence_digest"]:
            if prev_rk.get("status") in ("running", "done", "reconcile_needed"):
                try:
                    ar_mail.ack("gpt", [mid], note=f"duplicate of {rid} ({prev_rk['primary_mail']})", qdir=QUEUE_DIR)
                except (FileNotFoundError, ValueError):
                    pass
                events.append(f"DEDUP_REQUEST {mid}->{rid}")
                continue

        attempt_num = (jobs.get(mid, {}).get("attempts", 0)) + 1
        attempt_id = f"a{attempt_num}_{uuid.uuid4().hex[:8]}"

        def start(s, m=m, req=req, contract=contract, rid=rid, attempt_num=attempt_num, attempt_id=attempt_id):
            running = [job for job in s["jobs"].values() if job["status"] == "running"]
            previous = s["jobs"].get(m["id"])
            indexed = s["by_request_key"].get(rid)
            if (not _can_dispatch(contract, running, cfg)
                    or previous and (previous["status"] != "retry" or previous["attempts"] != attempt_num - 1)
                    or indexed and indexed["primary_mail"] != m["id"]):
                return False
            s["jobs"][m["id"]] = dict(
                request=str(req), sender=m.get("from", ""), subject=m.get("subject", ""),
                status="running", attempts=attempt_num, attempt_id=attempt_id,
                contract=contract, started=_now(), pid=-1, reply_sent=False, mail_acked=False,
                worker_claim_required=True,
            )
            s["by_request_key"][rid] = dict(
                primary_mail=m["id"], topic=contract["topic"], kind=contract["kind"],
                budget_gpuh=contract["budget_gpuh"], evidence_digest=contract["evidence_digest"],
                status="running", attempt_id=attempt_id,
            )
            return True
        if not _mutate(start):
            continue
        pid = _launch_reserved(mid, attempt_id, spawn, events)
        st = _state()
        jobs = st["jobs"]
        by_rk = st["by_request_key"]
        running_jobs = [job for job in jobs.values() if job["status"] == "running"]
        if pid is not None:
            events.append(f"STARTED {mid} pid={pid} kind={contract['kind']} sandbox={contract['sandbox_mode']}")

    _advance_local(cfg, spawn, events)
    jobs = _state()["jobs"]
    # P0-07: write heartbeat ONLY to HEARTBEAT_FILE (NEVER touches CONFIG_FILE or LEGACY_FILE!)
    _atomic(QUEUE_DIR / HEARTBEAT_FILE, dict(
        at=_now(), pid=os.getpid(), status="ok", running=sum(1 for j in jobs.values() if j.get("status") == "running"),
        reconcile_needed=sum(1 for j in jobs.values() if j.get("status") == "reconcile_needed"),
        events=events[-20:],
    ))
    return events


def status_line() -> str:
    cfg_info = load_config_info()
    jobs = _state()["jobs"]
    hb = {}
    for fn in (HEARTBEAT_FILE, LEGACY_FILE):
        p = QUEUE_DIR / fn
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(obj, dict) and "at" in obj:
                    hb = obj
                    break
            except (OSError, ValueError):
                pass
    age = _now() - float(hb.get("at", 0)) if hb else None
    run = [k for k, j in jobs.items() if j["status"] == "running"]
    rec = [k for k, j in jobs.items() if j["status"] == "reconcile_needed"]
    if not cfg_info["ok"]:
        host_state = f"CONFIG_ERROR({cfg_info['warning'][:40]})"
    elif cfg_info["status"] == "disabled":
        host_state = "DISABLED"
    elif age is None:
        host_state = "never"
    elif age < 300:
        host_state = f"up({age:.0f}s)"
    else:
        host_state = f"DOWN({age / 60:.0f}m)"
    rec_part = f" reconcile={len(rec)}" if rec else ""
    return (f"GPTB | host={host_state} "
            f"running={len(run)} done={sum(1 for j in jobs.values() if j['status'] == 'done')} "
            f"retry={sum(1 for j in jobs.values() if j['status'] == 'retry')}{rec_part}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPT 委托宿主（ar_mail gpt 信箱 → codex exec → 回执）")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tick")
    sp.add_parser("status")
    r = sp.add_parser("run")
    r.add_argument("--mail", required=True)
    r.add_argument("--attempt")
    dr = sp.add_parser("dry-run", help="发信前 0-Token 本地预检 request.md 权限合同与 context_pack 体积")
    dr.add_argument("--request", required=True)
    dr.add_argument("--from-lane", default="")
    dr.add_argument("--subject", default="")
    adopt = sp.add_parser("adopt-mothers", help="核验并登记指定题号的已有实验母窗")
    adopt.add_argument("topics", nargs="+")
    apply_mode = adopt.add_mutually_exclusive_group(required=True)
    apply_mode.add_argument("--dry-run", action="store_true")
    apply_mode.add_argument("--apply", action="store_true")
    rh = sp.add_parser("reconcile-harvest", help="按已落盘收果文件与远端状态核验实耗，结账 reconcile_needed 基础设施失败单或已落盘科学产物（绝不清零）")
    rh.add_argument("--request", required=True, help="Bridge request key (e.g. NV504-10-general-execution-0011-...)")
    rh.add_argument("--note", default="", help="Optional audit note")
    rh.add_argument("--science", action="store_true", help="Verify completed done/rc=0 scientific harvest for host-verified collection -> read-only accept")
    rh.add_argument("--upgrade-legacy-aliases", action="store_true", help="Monotonically book delta for a legacy R7 settled proof under-billed by newly recognized wall_s/elapsed/cpu_s aliases")
    rh_mode = rh.add_mutually_exclusive_group(required=True)
    rh_mode.add_argument("--dry-run", action="store_true")
    rh_mode.add_argument("--apply", action="store_true")
    vu = sp.add_parser(
        "verify-unsubmitted-zero-gpu",
        help="monitor 专属：客观机器核验零提交未开工（requested/无 workdir/零 GPU 任务/日志零工具调用）的 reconcile_needed 执行单并写入 0-GPU 证明",
    )
    vu.add_argument("--request", required=True, help="Bridge request key (e.g. NV505-11-general-execution-0002-...)")
    vu.add_argument("--note", default="", help="Optional audit note")
    vu_mode = vu.add_mutually_exclusive_group(required=True)
    vu_mode.add_argument("--dry-run", action="store_true")
    vu_mode.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "verify-unsubmitted-zero-gpu":
        info = load_config_info()
        if not info["ok"]:
            print(info["warning"], file=sys.stderr)
            return 3
        repo_root = Path(info["config"]["repo"]).resolve()
        try:
            res = verify_unsubmitted_zero_gpu_request(a.request, repo_root, apply=a.apply, note=a.note)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"VERIFY_UNSUBMITTED_ZERO_GPU_ERROR: {exc}", file=sys.stderr)
            return 3
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if a.cmd == "reconcile-harvest":
        info = load_config_info()
        if not info["ok"]:
            print(info["warning"], file=sys.stderr)
            return 3
        repo_root = Path(info["config"]["repo"]).resolve()
        try:
            res = reconcile_harvest_actual_cost(
                a.request,
                repo_root,
                apply=a.apply,
                note=a.note,
                science=a.science,
                upgrade_legacy_aliases=a.upgrade_legacy_aliases,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"RECONCILE_HARVEST_ERROR: {exc}", file=sys.stderr)
            return 3
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if a.cmd == "adopt-mothers":
        info = load_config_info()
        if not info["ok"]:
            print(info["warning"], file=sys.stderr)
            return 3
        repo_root = Path(info["config"]["repo"]).resolve()
        try:
            report = _adopt_mothers(a.topics, repo_root, dry_run=a.dry_run)
        except (OSError, ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 3
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 3 if any(row["status"] == "unavailable" for row in report.values()) else 0
    if a.cmd == "dry-run":
        cfg_info = load_config_info()
        cfg = cfg_info["config"]
        req_p = Path(a.request).resolve()
        if not req_p.is_file():
            print(f"DRY_RUN_FAIL: request file not found: {req_p}")
            return 2
        parsed = parse_request(req_p)
        msg = {
            "from": a.from_lane or str(parsed["meta"].get("from") or ""),
            "subject": a.subject or f"[GPT委托][{parsed['meta'].get('kind', '?')}] {parsed['meta'].get('topic', '')}",
        }
        ok_c, errs_c, contract = validate_contract(req_p, parsed, msg, cfg, _state())
        ctx_pack = _build_context_pack(
            parsed["meta"], req_p, Path(cfg["repo"]), max_bytes=int(cfg.get("context_pack_max_bytes", 16000) or 16000),
            request_body=parsed["body"],
        )
        route = contract.get("route") or resolve_model_and_effort(
            contract["kind"], parsed["meta"], parsed.get("body") or "", cfg, contract
        )
        if ok_c:
            print(
                f"DRY_RUN_OK id={contract['id']} kind={contract['kind']} "
                f"profile={route['profile']} model={route['model']} effort={route['effort']} "
                f"sandbox={contract['sandbox_mode']} context_pack_bytes={len(ctx_pack.encode('utf-8'))} "
                f"reason={route['reason']}"
            )
            for w in route["warnings"]:
                print(f"  WARN: {w}")
            return 0
        print(
            f"DRY_RUN_BLOCKED (profile={route['profile']} model={route['model']} effort={route['effort']}):"
        )
        for e in errs_c:
            print(f"  - {e}")
        return 3
    if a.cmd == "status":
        print(status_line())
        for k, j in _state()["jobs"].items():
            print(f"  [{j['status']:<16}] {k} try={j.get('attempts')} verdict={j.get('verdict', '-')} {j.get('subject', '')[:70]}")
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
