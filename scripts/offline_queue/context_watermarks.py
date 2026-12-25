#!/usr/bin/env python3
"""Shared role-based context watermarks & zero-gap self-rotation helper (2026-12-24).

Single source of truth imported by:
- wait_job_done.py (patrol HUB_ROTATION_RECOMMENDED & ROTATION_STALLED)
- gpu_queue.py (submit-time role-aware hard cap & soft hint; never blocks wait/query/collect)
- auto_monitor_daemon.py (fast-lane ops/rotation failure alerts)
- Antigravity conversations (CLI `check` / `rotate` / `ack-ready` / `status`)

Design guarantees (jointly reviewed with Codex Astra High, PIPE-CTX-20261223-an1):
1. Role-tiered watermarks (including ~31-38.5k system prompt overhead):
   - direction (NV* lanes) / idea_manager (im-*) / default: soft 720k, hard 820k
   - monitor (repo_manager) / controller (cross-lane): soft 500k, hard 600k
   - auditor (independent cold review): soft 220k, hard 300k
   - upgrade (pipeline_optimizer): disabled (manual rotation by user)
2. Idempotent zero-gap rotation (`rotate`):
   - Creates successor via local Antigravity ConversationService using role_models.json.
   - Waits for real binding takeover or explicit READY receipt before authorizing old window exit.
   - Prevents dual-master via rotation_state.lock + (target, from_cid) idempotency key.
   - If successor fails or times out, old window keeps minimal collect/ops capability and daemon escalates.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
_ENV_Q = os.environ.get("AUTO_RESEARCH_QUEUE_DIR", "").strip()
if _ENV_Q:
    DEFAULT_QUEUE_DIR = Path(_ENV_Q).resolve()
else:
    _SHARED = Path(r"C:\Users\33539\Desktop\auto\offline-queue")
    DEFAULT_QUEUE_DIR = _SHARED if _SHARED.is_dir() else HERE

DEFAULT_BRAIN_DIR = Path(os.environ.get("ANTIGRAVITY_BRAIN_DIR") or r"C:\Users\33539\.gemini\antigravity\brain")
POLICY_FILE = "context_watermarks.json"
ROTATION_STATE_FILE = "rotation_state.json"
ROTATION_LOCK_FILE = "rotation_state.lock"
ROTATIONS_DIR = "rotations"

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": 1,
    "policy_version": "2026-12-24.3",
    "codex_ratio": 0.45,
    "codex_reuse_window_ratio": 0.75,
    "rotation_ready_timeout_s": 120,
    "rotation_stall_alert_s": 300,
    "rotation_max_attempts": 2,
    "roles": {
        "direction": {"soft": 720_000, "hard": 820_000, "fallback_kb": 1950.0},
        "idea_manager": {"soft": 720_000, "hard": 820_000, "fallback_kb": 1950.0},
        "controller": {"soft": 500_000, "hard": 600_000, "fallback_kb": 1400.0},
        "monitor": {"soft": 500_000, "hard": 600_000, "fallback_kb": 1400.0},
        "upgrade": {"soft": 0, "hard": 0, "fallback_kb": 0.0, "disabled": True},
        "auditor": {"soft": 220_000, "hard": 300_000, "fallback_kb": 680.0},
        "default": {"soft": 720_000, "hard": 820_000, "fallback_kb": 1950.0},
    },
}

ROLE_ALIASES = {
    "repo_manager": "monitor",
    "monitor": "monitor",
    "pipeline_optimizer": "upgrade",
    "upgrade": "upgrade",
    "cold_water_auditor": "auditor",
    "early_auditor": "auditor",
    "auditor": "auditor",
    "lead_controller": "controller",
    "controller": "controller",
    "idea_manager": "idea_manager",
    "idea-manager": "idea_manager",
    "direction": "direction",
    "lane": "direction",
}


def _now() -> float:
    return time.time()


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{int(time.time() * 1e6)}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_text(path: Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8-sig", errors="ignore").strip()
    except OSError:
        pass
    return ""


def _read_json(path: Path, default: Any) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        pass
    return default


@contextmanager
def _file_lock(qdir: Path, name: str = ROTATION_LOCK_FILE, timeout_s: float = 10.0):
    lock_path = qdir / name
    deadline = _now() + timeout_s
    fd = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"{os.getpid()} {_now():.3f}\n".encode("ascii"))
            break
        except FileExistsError:
            try:
                if lock_path.is_file() and (_now() - lock_path.stat().st_mtime) > 60.0:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if _now() >= deadline:
                raise TimeoutError(f"lock timeout: {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def load_policy(qdir: Path | None = None) -> dict[str, Any]:
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    policy = json.loads(json.dumps(DEFAULT_POLICY))
    override = _read_json(q / POLICY_FILE, None)
    if isinstance(override, dict):
        for k in (
            "schema_version",
            "policy_version",
            "codex_ratio",
            "codex_reuse_window_ratio",
            "rotation_ready_timeout_s",
            "rotation_stall_alert_s",
            "rotation_max_attempts",
        ):
            if k in override and override[k] is not None:
                policy[k] = override[k]
        if isinstance(override.get("roles"), dict):
            for rk, rv in override["roles"].items():
                if not isinstance(rv, dict):
                    continue
                canon = canonical_role(rk)
                cur = dict(policy["roles"].get(canon, policy["roles"]["default"]))
                for fld in ("soft", "hard", "fallback_kb"):
                    if fld in rv and rv[fld] is not None:
                        cur[fld] = float(rv[fld]) if fld == "fallback_kb" else int(rv[fld])
                if "disabled" in rv:
                    cur["disabled"] = bool(rv["disabled"])
                if cur["hard"] < cur["soft"]:
                    cur["hard"] = cur["soft"]
                policy["roles"][canon] = cur
    return policy


def canonical_role(role_or_tag: str | None) -> str:
    raw = (role_or_tag or "").strip().lower()
    if not raw:
        return "default"
    if raw in ROLE_ALIASES:
        return ROLE_ALIASES[raw]
    if raw.startswith("lane:") or raw.startswith("nv") or raw.startswith("gpt-"):
        return "direction"
    if raw.startswith("im-") or raw.startswith("im_") or raw.startswith("idea_manager"):
        return "idea_manager"
    return "default"


def role_limits(role_or_tag: str | None, policy: dict[str, Any] | None = None) -> tuple[str, int, int, float]:
    pol = policy or load_policy()
    canon = canonical_role(role_or_tag)
    roles = pol.get("roles") or DEFAULT_POLICY["roles"]
    cfg = roles.get(canon) or roles.get("default") or DEFAULT_POLICY["roles"]["default"]
    return canon, int(cfg["soft"]), int(cfg["hard"]), float(cfg.get("fallback_kb", 650.0))


def resolve_cid_identity(cid: str, qdir: Path | None = None) -> tuple[str, str, str]:
    """Return (canonical_role, display_tag, target_name) for a conversation ID."""
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    cid_norm = (cid or "").strip().lower()
    if not cid_norm:
        return "default", "unknown", ""

    fixed = (
        ("monitor", "repo_manager", "monitor", "repo_manager_id.txt"),
        ("upgrade", "pipeline_optimizer", "upgrade", "pipeline_optimizer_id.txt"),
        ("auditor", "cold_water_auditor", "auditor", "early_auditor_id.txt"),
        ("controller", "lead_controller", "controller", "lead_controller_id.txt"),
        ("idea_manager", "idea_manager", "idea-manager", "idea_manager_id.txt"),
    )
    for role, tag, target, fn in fixed:
        if _read_text(q / fn).lower() == cid_norm:
            return role, tag, target

    try:
        for fp in sorted(q.glob("idea_manager_*_id.txt")):
            if _read_text(fp).lower() == cid_norm:
                tag = fp.stem.replace("idea_manager_", "").replace("_id", "").replace("_", "-")
                return "idea_manager", tag, tag
    except OSError:
        pass

    ldata = _read_json(q / "nv_lanes.json", {})
    lanes = ldata.get("lanes") if isinstance(ldata, dict) else []
    if isinstance(lanes, list):
        # Active lanes first
        for want_active in (True, False):
            for ln in lanes:
                if not isinstance(ln, dict):
                    continue
                if bool(ln.get("active")) != want_active:
                    continue
                if str(ln.get("cid") or "").strip().lower() == cid_norm:
                    name = str(ln.get("name") or "?").strip()
                    return "direction", f"lane:{name}", name

    return "default", f"cid:{cid_norm[:8]}", cid_norm[:8]


def read_antigravity_context_tokens(cid: str, brain_dir: Path | None = None) -> int | None:
    """Return latest prompt context tokens (input_tokens + cache_read_tokens) from transcript tail."""
    bdir = Path(brain_dir) if brain_dir else DEFAULT_BRAIN_DIR
    cid_clean = (cid or "").strip()
    if not cid_clean:
        return None
    log_dir = bdir / cid_clean / ".system_generated" / "logs"
    for fname in ("transcript.jsonl", "transcript_full.jsonl"):
        tf = log_dir / fname
        if not tf.is_file():
            continue
        try:
            with tf.open("rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 262_144))
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if '"input_tokens"' not in line and '"cache_read_tokens"' not in line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                in_tok = obj.get("input_tokens")
                if in_tok is None:
                    in_tok = usage.get("input_tokens")
                cr_tok = obj.get("cache_read_tokens")
                if cr_tok is None:
                    cr_tok = usage.get("cache_read_tokens")
                tok = int(in_tok or 0) + int(cr_tok or 0)
            except (ValueError, TypeError, AttributeError, OverflowError):
                continue
            if tok > 0:
                return tok
    return None


def read_transcript_kb(cid: str, brain_dir: Path | None = None) -> float | None:
    bdir = Path(brain_dir) if brain_dir else DEFAULT_BRAIN_DIR
    cid_clean = (cid or "").strip()
    if not cid_clean:
        return None
    log_dir = bdir / cid_clean / ".system_generated" / "logs"
    for fname in ("transcript.jsonl", "transcript_full.jsonl"):
        tf = log_dir / fname
        if tf.is_file():
            try:
                return tf.stat().st_size / 1024.0
            except OSError:
                continue
    return None


def evaluate_cid_watermark(
    cid: str,
    qdir: Path | None = None,
    brain_dir: Path | None = None,
    role_hint: str | None = None,
    tag_hint: str | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    pol = policy or load_policy(q)
    resolved_role, resolved_tag, resolved_target = resolve_cid_identity(cid, q)
    role = canonical_role(role_hint) if role_hint else resolved_role
    tag = tag_hint or resolved_tag
    if role == "default" and tag_hint:
        role = canonical_role(tag_hint)
    canon_role, soft, hard, fallback_kb = role_limits(role, pol)
    role_cfg = (pol.get("roles") or {}).get(canon_role) or {}
    disabled = bool(role_cfg.get("disabled")) or (soft <= 0 and hard <= 0)
    tok = read_antigravity_context_tokens(cid, brain_dir)
    kb = read_transcript_kb(cid, brain_dir)

    level = "OK"
    source = "missing"
    warn_str = ""
    if disabled:
        source = "disabled"
    elif tok is not None:
        source = "tokens"
        if tok >= hard:
            level = "HARD"
            warn_str = f"{tag}({cid[:8]}:{tok // 1000}k>={hard // 1000}k tokens [HARD])"
        elif tok >= soft:
            level = "SOFT"
            warn_str = f"{tag}({cid[:8]}:{tok // 1000}k>={soft // 1000}k tokens [SOFT])"
    elif kb is not None:
        source = "kb"
        if kb >= fallback_kb:
            level = "HARD"
            warn_str = f"{tag}({cid[:8]}:{kb:.0f}KB>={fallback_kb:.0f}KB [HARD])"

    return {
        "cid": cid,
        "role": canon_role,
        "tag": tag,
        "target": resolved_target or tag,
        "tokens": tok,
        "kb": round(kb, 1) if kb is not None else None,
        "soft": soft,
        "hard": hard,
        "fallback_kb": fallback_kb,
        "disabled": disabled,
        "level": level,
        "source": source,
        "warn": warn_str,
        "policy_version": pol.get("policy_version", DEFAULT_POLICY["policy_version"]),
    }


def _current_bound_cid(role: str, target: str, qdir: Path) -> str:
    canon = canonical_role(role)
    if canon == "monitor":
        return _read_text(qdir / "repo_manager_id.txt")
    if canon == "upgrade":
        return _read_text(qdir / "pipeline_optimizer_id.txt")
    if canon == "auditor":
        return _read_text(qdir / "early_auditor_id.txt")
    if canon == "controller":
        return _read_text(qdir / "lead_controller_id.txt")
    if canon == "idea_manager":
        if target in ("idea-manager", "idea_manager", ""):
            return _read_text(qdir / "idea_manager_id.txt")
        slug = target.replace("-", "_")
        fp = qdir / f"idea_manager_{slug}_id.txt"
        return _read_text(fp)
    if canon == "direction":
        ldata = _read_json(qdir / "nv_lanes.json", {})
        for ln in (ldata.get("lanes") or []):
            if isinstance(ln, dict) and ln.get("active") and str(ln.get("name") or "") == target:
                return str(ln.get("cid") or "").strip()
    return ""


def _lane_meta(target: str, qdir: Path) -> dict[str, Any]:
    ldata = _read_json(qdir / "nv_lanes.json", {})
    for ln in (ldata.get("lanes") or []):
        if isinstance(ln, dict) and str(ln.get("name") or "") == target:
            return ln
    return {}


def _ready_marker_path(qdir: Path, new_cid: str) -> Path:
    return qdir / ROTATIONS_DIR / f"{new_cid}.ready.json"


def _is_successor_ready(role: str, target: str, new_cid: str, qdir: Path, *, from_cid: str = "") -> tuple[bool, str]:
    if not new_cid:
        return False, ""
    canon = canonical_role(role)
    bound = _current_bound_cid(canon, target, qdir)
    if bound and bound.lower() == new_cid.lower():
        return True, "binding_switched"
    marker = _ready_marker_path(qdir, new_cid)
    if marker.is_file():
        data = _read_json(marker, None)
        if not isinstance(data, dict):
            return False, ""
        m_role = canonical_role(str(data.get("role") or ""))
        m_target = str(data.get("target") or "")
        m_new = str(data.get("new_cid") or "")
        m_from = str(data.get("from_cid") or "")
        if m_role == canon and m_target == target and m_new.lower() == new_cid.lower():
            if not from_cid or m_from.lower() == from_cid.lower():
                return True, "ready_marker"
    return False, ""


def _model_for_role(role: str, qdir: Path) -> str:
    models = _read_json(qdir / "role_models.json", {})
    canon = canonical_role(role)
    key_map = {
        "monitor": "monitor",
        "direction": "direction",
        "idea_manager": "idea_manager",
        "auditor": "review",
        "controller": "review",
        "upgrade": "direction",
        "default": "direction",
    }
    if isinstance(models, dict):
        m = models.get(canon) or models.get(key_map.get(canon, "direction"))
        if isinstance(m, str) and re.fullmatch(r"[A-Za-z0-9._-]+", m):
            return m
    return "gemini-4-neon-medium" if canon == "monitor" else "gemini-4-neon-high"


def _build_takeover_prompt(
    role: str,
    target: str,
    from_cid: str,
    handover_path: str,
    qdir: Path,
    extra_prompt: str = "",
) -> str:
    canon = canonical_role(role)
    q_str = str(qdir)
    ho = handover_path.strip()
    ho_line = f"1. 必读交接单：`{ho}`（已包含当前状态、在途任务、未决项与禁止重做项）。" if ho else "1. 先核对对应角色最新状态与未消费信箱。"

    if canon == "monitor":
        role_doc = f"{q_str}\\role_prompts\\06_repo_manager.md"
        bind_step = (
            "2. 在 `$env:AUTO_RESEARCH_MODE='explore'` 下原子接管 `monitor` 绑定：\n"
            f"   `python -X utf8 {q_str}\\wait_job_done.py --bind-role monitor --cid $env:ANTIGRAVITY_CONVERSATION_ID --replace {from_cid}`"
        )
        wait_cmd = f"python -X utf8 {q_str}\\ar_mail.py wait --to monitor"
        extra_rules = (
            "3. 消费 `monitor` 未读告警并核验 `:8768` 看板在线，处理完逐封 `ack`。\n"
            "4. 挂唯一 0-Token 监听后进入待机（严禁挂 `schedule`，严禁复活退役研究线）。"
        )
    elif canon == "upgrade":
        role_doc = f"{q_str}\\role_prompts\\01_pipeline_upgrade.md"
        bind_step = (
            "2. 将本窗真实 `$env:ANTIGRAVITY_CONVERSATION_ID` 无 BOM UTF-8 写入：\n"
            f"   `[IO.File]::WriteAllText('{q_str}\\pipeline_optimizer_id.txt', $env:ANTIGRAVITY_CONVERSATION_ID, (New-Object System.Text.UTF8Encoding $false))`"
        )
        wait_cmd = f"python -X utf8 {q_str}\\ar_mail.py wait --to upgrade"
        extra_rules = (
            "3. 检查 `upgrade` 未读信箱；未获钱磊明确指令前不主动改码或提 PR。\n"
            "4. 挂唯一 0-Token 监听后进入待机（严禁挂 `schedule`）。"
        )
    elif canon == "idea_manager":
        role_doc = f"{q_str}\\role_prompts\\02_idea_manager.md"
        slug = target.replace("-", "_")
        id_file = f"{q_str}\\idea_manager_id.txt" if target in ("idea-manager", "idea_manager", "") else f"{q_str}\\idea_manager_{slug}_id.txt"
        bind_step = (
            "2. 将本窗真实 `$env:ANTIGRAVITY_CONVERSATION_ID` 无 BOM UTF-8 写入：\n"
            f"   `[IO.File]::WriteAllText('{id_file}', $env:ANTIGRAVITY_CONVERSATION_ID, (New-Object System.Text.UTF8Encoding $false))`"
        )
        mail_addr = target if target else "idea-manager"
        wait_cmd = f"python -X utf8 {q_str}\\ar_mail.py wait --to {mail_addr} --timeout 14400"
        extra_rules = (
            f"3. **找 Idea 先看真问题与可行性，包装放后面（2026-12-24 钱磊拍板）**：① **全组统一目标 = ICML 2027**（禁改挂 RSS/IROS）；② **以核心科学问题为界，不按算力/硬件切割 Idea，0-GPU 绝不比合理用 GPU 更受欢迎**；③ **取消 GPU 卡时硬上限**，只要实验还能说明科学现象或核心证据可按批追加卡时（轻量训练 Stage-0 可直批 1.5–3.0+ GPUh）；④ 优先借鉴顶会真中稿论文的实验可行性、追查上游工作谱系并独立解剖实验与上游漏洞（不盲信作者自述 Limitation），概念名与叙事包装放到跑出扎实证据后在收口成文阶段再做；**全线至少使用 Neon High，充分发挥 Codex 全 Astra High 执行端快速推进实验的分工优势**。\n"
            f"4. 读取 `{mail_addr}` 信箱与对应方向索引，接续未决事项（仅在旧在途实际绑定失效且符合原授权时办理 `G rebind`，其余旧在途按原键静态接续）。\n"
            "5. 挂唯一 0-Token 监听进入待机（严禁挂 `schedule`）。"
        )
    elif canon == "direction":
        role_doc = f"{q_str}\\role_prompts\\03_direction_lane.md"
        lmeta = _lane_meta(target, qdir)
        owner = str(lmeta.get("owner") or "").strip()
        track = str(lmeta.get("track") or target).strip().replace('"', "'")
        owner_arg = f' --owner "{owner}"' if owner else ""
        bind_step = (
            "2. 在 `$env:AUTO_RESEARCH_MODE='explore'` 下原子接管方向线绑定（严禁双主）：\n"
            f'   `python -X utf8 {q_str}\\wait_job_done.py --enroll-lane {target} --cid $env:ANTIGRAVITY_CONVERSATION_ID --replace {from_cid}{owner_arg} --track "{track}"`'
        )
        wait_cmd = f"python -X utf8 {q_str}\\ar_mail.py wait --to {target} --timeout 14400"
        extra_rules = (
            f"3. **找 Idea 先看真问题与可行性，包装放后面（2026-12-24 钱磊拍板）**：① **全部投稿目标统一为 ICML 2027**（禁降级改挂 RSS/IROS）；② **以核心科学问题为界，严禁按算力/硬件切割 Idea，0-GPU 相比合理使用 GPU 绝无任何偏好**；③ **取消 GPU 卡时硬上限**（轻量训练探针可批 1.5–3.0+ GPUh，只要实验仍能说明现象即可按批继续用卡）；④ 借鉴近期顶会真中稿论文的实验可行性、深挖上游工作谱系并独立解剖实验与上游漏洞（不盲信作者自述 Limitation），概念包装放到出硬证据后的收口成文阶段，实验服务主主张与 2–4 张决定性主图表。\n"
            f"4. **Antigravity + Codex 清晰分工与零机械运维铁律（`MOTHER-LOOP-1224` + 2026-12-24 架构精简）**：你（至少 `gemini-4-neon-high`）专攻大方向调研与上游批判、提炼核心 Idea、可行性核查、双路查重、正式立项、独立外审与真正产出科学数据后的科学判断/改向/止损/收口；新题完成后执行一次 `G handoff <题号> --research <原调研包> --due <带时区截止>`，题交一次后由 Codex 独占实验实施（一题一持久 Astra High 规划母窗 + Astra High 隔离执行端自修 + 独立只读 Astra High 验收 + 授权内续批），批内零发信、禁止双派；**严禁承接机械运维、翻查 `general.py`/`gpt_bridge_host.py`/`gpu_tasks.json`/`gpt_bridge_state.json` 源码或充当 `monitor <-> im-jepawm` 运维传话筒**（遇纯工程/控制器卡死仅发 1 封简短报修给 `monitor`/`upgrade` 即刻回归科研或静默待机）；**旧在途课题一律按原键静态接续，由总管批量 `G rebind` 承接，不重复派单**。\n"
            f"5. 检查 `{target}` 未读信箱与交接单中的在途课题，先消费已到科学结果或继续新题调研（绝不重复提交已开工任务）。\n"
            f"6. **唯一监听铁律**：凡本线课题均已走 Codex `G handoff`（自有 `lane={target}` 无在队 GPU 任务），待机时**一律只挂唯一 `ar_mail.py wait --to {target} --timeout 14400`，严禁再挂 `gpu_queue.py wait --lane {target}`，严禁双挂、严禁挂 `schedule`**。"
        )
    else:
        role_doc = f"{q_str}\\role_prompts\\00_common.md"
        bind_step = (
            f"2. 在 `$env:AUTO_RESEARCH_MODE='explore'` 下按 `{canon}` 规范接管绑定（`--replace {from_cid}`）。"
        )
        wait_cmd = f"python -X utf8 {q_str}\\ar_mail.py wait --to {target}"
        extra_rules = "3. 检查未读信箱与交接单，接续未决任务并挂唯一 0-Token 监听。"

    parts = [
        f"你是 Auto-Research **{target}（{canon}）** 的自动无缝接班新窗口（接替旧窗 `{from_cid}`）。",
        "",
        "## 首轮必做（先读交接单 → 原子接管绑定 → 写 READY 回执 → 挂 0-Token 监听）",
        ho_line,
        f"- 角色规范按需查阅：`{role_doc}`（**不再重复整读 `00_common.md`**，共同纪律已在 `AGENTS.md`；严禁整读 `ARCHITECTURE.md` 等长文档；方向主窗**禁止直接批量 `search_web`**，统一交 `research` 子代理汇总回传）。",
        bind_step,
        f"- 接管成功后立即执行一次回执确认：`python -X utf8 {q_str}\\context_watermarks.py ack-ready --role {canon} --target {target} --from-cid {from_cid} --cid $env:ANTIGRAVITY_CONVERSATION_ID`",
        extra_rules,
        f"- 后台 0-Token 监听命令（`WaitMsBeforeAsync: 1000, NotificationTimeoutSeconds: 14400`）：`{wait_cmd}`",
        "",
        "## 后续防断档自旋换窗与交接单重心",
        "- 触达本角色软水位（`SOFT`）或预计下一轮跨越硬水位（`HARD`）时，**禁止直接停机等人工**：先写 `≤2KB` 交接单，再运行 `context_watermarks.py rotate` 自动拉起下一代接班窗，待返回 `ROTATE_READY` 确认新窗接管后再退出。",
        "- **交接单写法重心**：顶部优先写清 **① 宏观 Idea 与目标顶会定位 ② 以中稿为核心的主张/关键决定性证据进度/足以收口的成文边界 ③ 最高杠杆下一步与在途请求键/禁重做项**；**严禁堆砌局部细碎调参细节，不要过分执着于早期调研规范的繁琐实验套路**。",
    ]
    if extra_prompt.strip():
        parts.extend(["", "## 附加交接说明", extra_prompt.strip()])
    return "\n".join(parts) + "\n"


def _create_conversation(title: str, model: str, prompt: str, tags: list[str], env: dict[str, str] | None = None) -> tuple[str, str]:
    e = env if env is not None else os.environ
    project = (e.get("ANTIGRAVITY_PROJECT_ID") or "").strip()
    token = (e.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()
    address = (e.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
    if not token or not address:
        raise RuntimeError("ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN missing in environment")
    parsed = re.fullmatch(r"(localhost|\[::1\]|127(?:\.\d{1,3}){3}):([1-9]\d{0,4})", address, re.I)
    if not parsed or int(parsed[2]) > 65535:
        raise RuntimeError(f"invalid loopback ANTIGRAVITY_LS_ADDRESS: {address!r}")
    host = "127.0.0.1" if parsed[1].lower() == "localhost" else parsed[1].strip("[]")
    if not ipaddress.ip_address(host).is_loopback:
        raise RuntimeError(f"non-loopback address rejected: {host!r}")

    payload: dict[str, Any] = {
        "title": title,
        "model": model,
        "tags": tags,
        "prompt": [{"text": prompt}],
    }
    if project:
        payload["projectId"] = project
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    conn = http.client.HTTPConnection(host, int(parsed[2]), timeout=30)
    try:
        conn.request(
            "POST",
            "/product.v1.ConversationService/CreateConversation",
            body=raw,
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": token,
            },
        )
        resp = conn.getresponse()
        body_bytes = resp.read(256_000)
        if resp.status != 200:
            raise RuntimeError(f"CreateConversation HTTP {resp.status}: {body_bytes.decode('utf-8', 'replace')[:200]}")
        data = json.loads(body_bytes.decode("utf-8"))
        conv = data.get("conversation", data) if isinstance(data, dict) else {}
        cid = str(conv.get("id") or conv.get("conversationId") or "").strip()
        if not UUID_RE.fullmatch(cid):
            raise RuntimeError(f"CreateConversation returned invalid cid: {cid!r}")
        state = str((conv.get("state") or {}).get("runState") or "RUN_STATE_RUNNING")
        return cid, state
    finally:
        conn.close()


def _archive_conversation(cid: str, env: dict[str, str] | None = None) -> bool:
    """Best-effort archive superseded conversation via local ConversationService."""
    cid_clean = (cid or "").strip()
    if not UUID_RE.fullmatch(cid_clean):
        return False
    e = env if env is not None else os.environ
    token = (e.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()
    address = (e.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
    if not token or not address:
        return False
    parsed = re.fullmatch(r"(localhost|\[::1\]|127(?:\.\d{1,3}){3}):([1-9]\d{0,4})", address, re.I)
    if not parsed or int(parsed[2]) > 65535:
        return False
    host = "127.0.0.1" if parsed[1].lower() == "localhost" else parsed[1].strip("[]")
    try:
        if not ipaddress.ip_address(host).is_loopback:
            return False
    except ValueError:
        return False
    raw = json.dumps(
        {"conversationId": cid_clean, "annotations": {"archived": True}},
        ensure_ascii=False,
    ).encode("utf-8")
    conn = http.client.HTTPConnection(host, int(parsed[2]), timeout=5)
    try:
        conn.request(
            "POST",
            "/product.v1.ConversationService/UpdateConversation",
            body=raw,
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": token,
            },
        )
        resp = conn.getresponse()
        resp.read(65536)
        return resp.status == 200
    except Exception:
        return False
    finally:
        conn.close()


def _load_rotation_state(qdir: Path) -> dict[str, Any]:
    st = _read_json(qdir / ROTATION_STATE_FILE, None)
    if isinstance(st, dict) and isinstance(st.get("rotations"), dict):
        return st
    return {"schema_version": 1, "rotations": {}}


def rotate_conversation(
    role: str,
    target: str,
    from_cid: str,
    handover_path: str = "",
    title: str = "",
    extra_prompt: str = "",
    wait_ready_s: int | None = None,
    qdir: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Idempotently spawn successor conversation and wait for real takeover / READY receipt."""
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    pol = load_policy(q)
    canon = canonical_role(role)
    if not target:
        _, _, target = resolve_cid_identity(from_cid, q)
    if not target:
        target = canon
    timeout_s = int(wait_ready_s if wait_ready_s is not None else pol.get("rotation_ready_timeout_s", 120))
    max_attempts = int(pol.get("rotation_max_attempts", 2))
    key = f"{target}:{from_cid}"
    model = _model_for_role(canon, q)
    date_tag = datetime.now().strftime("%m-%d %H:%M")
    conv_title = title.strip() or f"{target} 自动接班 ({date_tag})"

    new_cid = ""
    reused = False
    reused_ready_result: dict[str, Any] | None = None
    reused_should_archive = False
    with _file_lock(q):
        st = _load_rotation_state(q)
        rec = st["rotations"].get(key)
        if isinstance(rec, dict):
            existing_cid = str(rec.get("new_cid") or "").strip()
            if existing_cid:
                ok, how = _is_successor_ready(canon, target, existing_cid, q, from_cid=from_cid)
                if ok:
                    already_arch = bool(rec.get("from_archived"))
                    reused_should_archive = bool(
                        from_cid and from_cid.lower() != existing_cid.lower() and not already_arch
                    )
                    rec["status"] = "completed"
                    rec["ready_via"] = how
                    rec["completed_at"] = rec.get("completed_at") or _iso_now()
                    _atomic_json(q / ROTATION_STATE_FILE, st)
                    reused_ready_result = {
                        "status": "READY",
                        "reused": True,
                        "key": key,
                        "role": canon,
                        "target": target,
                        "from_cid": from_cid,
                        "new_cid": existing_cid,
                        "ready_via": how,
                        "from_archived": already_arch,
                    }
                else:
                    age_s = _now() - float(rec.get("created_ts") or 0.0)
                    if rec.get("status") == "pending" and age_s < float(pol.get("rotation_stall_alert_s", 300)):
                        new_cid = existing_cid
                        reused = True
            if reused_ready_result is None:
                attempts = int(rec.get("attempts") or 0)
                if not new_cid and attempts >= max_attempts:
                    rec["status"] = "failed"
                    rec["last_error"] = f"max_attempts({max_attempts}) reached without READY"
                    rec["updated_at"] = _iso_now()
                    _atomic_json(q / ROTATION_STATE_FILE, st)
                    return {
                        "status": "FAILED",
                        "key": key,
                        "role": canon,
                        "target": target,
                        "from_cid": from_cid,
                        "new_cid": existing_cid,
                        "error": rec["last_error"],
                    }
        else:
            rec = {"attempts": 0}

        if reused_ready_result is None and not new_cid:
            prompt = _build_takeover_prompt(canon, target, from_cid, handover_path, q, extra_prompt)
            tags = ["auto-rotate", canon, target]
            try:
                created_cid, run_state = _create_conversation(conv_title, model, prompt, tags, env=env)
            except Exception as exc:
                rec.update({
                    "role": canon,
                    "target": target,
                    "from_cid": from_cid,
                    "status": "failed",
                    "attempts": int(rec.get("attempts") or 0) + 1,
                    "last_error": f"{type(exc).__name__}: {exc}",
                    "updated_at": _iso_now(),
                    "created_ts": float(rec.get("created_ts") or _now()),
                })
                st["rotations"][key] = rec
                _atomic_json(q / ROTATION_STATE_FILE, st)
                return {
                    "status": "FAILED",
                    "key": key,
                    "role": canon,
                    "target": target,
                    "from_cid": from_cid,
                    "error": rec["last_error"],
                }
            new_cid = created_cid
            rec.update({
                "role": canon,
                "target": target,
                "from_cid": from_cid,
                "new_cid": new_cid,
                "model": model,
                "title": conv_title,
                "handover": handover_path,
                "run_state": run_state,
                "status": "pending",
                "attempts": int(rec.get("attempts") or 0) + 1,
                "created_at": _iso_now(),
                "created_ts": _now(),
                "updated_at": _iso_now(),
            })
            st["rotations"][key] = rec
            _atomic_json(q / ROTATION_STATE_FILE, st)

    if reused_ready_result is not None:
        if reused_should_archive:
            archived_now = _archive_conversation(from_cid, env=env)
            if archived_now:
                with _file_lock(q):
                    st = _load_rotation_state(q)
                    rec = st["rotations"].get(key)
                    if isinstance(rec, dict):
                        rec["from_archived"] = True
                        rec["updated_at"] = _iso_now()
                        _atomic_json(q / ROTATION_STATE_FILE, st)
                reused_ready_result["from_archived"] = True
            else:
                with _file_lock(q):
                    st = _load_rotation_state(q)
                    rec = st["rotations"].get(key)
                    reused_ready_result["from_archived"] = bool(isinstance(rec, dict) and rec.get("from_archived"))
        return reused_ready_result

    # Wait outside lock until successor takes over binding or writes verified READY marker
    t0 = _now()
    deadline = t0 + max(0, timeout_s)
    ready_ok, ready_via = _is_successor_ready(canon, target, new_cid, q, from_cid=from_cid)
    while not ready_ok and _now() < deadline:
        time.sleep(2.0)
        ready_ok, ready_via = _is_successor_ready(canon, target, new_cid, q, from_cid=from_cid)

    already_archived = False
    should_archive = False
    with _file_lock(q):
        st = _load_rotation_state(q)
        rec = st["rotations"].get(key) or {}
        if ready_ok:
            rec["status"] = "completed"
            rec["ready_via"] = ready_via
            rec["completed_at"] = _iso_now()
            rec["updated_at"] = _iso_now()
            already_archived = bool(rec.get("from_archived"))
            should_archive = bool(from_cid and from_cid.lower() != new_cid.lower() and not already_archived)
            st["rotations"][key] = rec
            _atomic_json(q / ROTATION_STATE_FILE, st)
        else:
            rec["updated_at"] = _iso_now()
            st["rotations"][key] = rec
            _atomic_json(q / ROTATION_STATE_FILE, st)
            return {
                "status": "PENDING_RECOVERY",
                "reused": reused,
                "key": key,
                "role": canon,
                "target": target,
                "from_cid": from_cid,
                "new_cid": new_cid,
                "elapsed_s": round(_now() - t0, 1),
            }

    archived_old = already_archived
    if should_archive:
        archived_now = _archive_conversation(from_cid, env=env)
        if archived_now:
            with _file_lock(q):
                st = _load_rotation_state(q)
                rec = st["rotations"].get(key)
                if isinstance(rec, dict):
                    rec["from_archived"] = True
                    rec["updated_at"] = _iso_now()
                    _atomic_json(q / ROTATION_STATE_FILE, st)
            archived_old = True
        else:
            with _file_lock(q):
                st = _load_rotation_state(q)
                rec = st["rotations"].get(key)
                if isinstance(rec, dict):
                    archived_old = bool(rec.get("from_archived"))
                    if "from_archived" not in rec:
                        rec["from_archived"] = False
                        rec["updated_at"] = _iso_now()
                        _atomic_json(q / ROTATION_STATE_FILE, st)
    return {
        "status": "READY",
        "reused": reused,
        "key": key,
        "role": canon,
        "target": target,
        "from_cid": from_cid,
        "new_cid": new_cid,
        "ready_via": ready_via,
        "from_archived": archived_old,
        "elapsed_s": round(_now() - t0, 1),
    }


def ack_ready(
    role: str,
    target: str,
    from_cid: str,
    new_cid: str,
    qdir: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate takeover identity inside the rotation lock BEFORE writing ready marker or committing completion."""
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    canon = canonical_role(role)
    marker = _ready_marker_path(q, new_cid)
    key = f"{target}:{from_cid}"
    should_archive = bool(from_cid and new_cid and from_cid.lower() != new_cid.lower())
    matched_rec = False
    already_archived = False
    with _file_lock(q):
        st = _load_rotation_state(q)
        rec = st["rotations"].get(key)
        bound_now = _current_bound_cid(canon, target, q)
        matched_rec = (
            isinstance(rec, dict)
            and canonical_role(str(rec.get("role") or "")) == canon
            and str(rec.get("target") or "") == target
            and str(rec.get("from_cid") or "").lower() == from_cid.lower()
            and str(rec.get("new_cid") or "").lower() == new_cid.lower()
        )
        matched_bound = bool(bound_now and bound_now.lower() == new_cid.lower())
        if not matched_rec and not matched_bound:
            raise ValueError(
                f"ROTATE_ACK_MISMATCH: refused unverified ack-ready for role={canon} target={target} "
                f"from={from_cid[:8]} new={new_cid[:8]}"
            )
        already_archived = bool(matched_rec and isinstance(rec, dict) and rec.get("from_archived"))
        payload = {
            "role": canon,
            "target": target,
            "from_cid": from_cid,
            "new_cid": new_cid,
            "at": _iso_now(),
        }
        _atomic_json(marker, payload)
        if matched_rec:
            rec["status"] = "completed"
            rec["ready_via"] = "ack_ready"
            rec["completed_at"] = _iso_now()
            rec["updated_at"] = _iso_now()
            _atomic_json(q / ROTATION_STATE_FILE, st)
    if matched_rec and should_archive and not already_archived:
        archived_old = _archive_conversation(from_cid, env=env)
        if archived_old:
            with _file_lock(q):
                st = _load_rotation_state(q)
                rec = st["rotations"].get(key)
                if isinstance(rec, dict):
                    rec["from_archived"] = True
                    rec["updated_at"] = _iso_now()
                    _atomic_json(q / ROTATION_STATE_FILE, st)
            payload["from_archived"] = True
        else:
            with _file_lock(q):
                st = _load_rotation_state(q)
                rec = st["rotations"].get(key)
                payload["from_archived"] = bool(isinstance(rec, dict) and rec.get("from_archived"))
    elif already_archived:
        payload["from_archived"] = True
    return payload


def check_stalled_rotations(qdir: Path | None = None, stall_s: float | None = None) -> list[str]:
    """Return ROTATION_STALLED alert tokens; reads & updates rotation_state.json atomically inside one lock."""
    q = Path(qdir) if qdir else DEFAULT_QUEUE_DIR
    pol = load_policy(q)
    limit_s = float(stall_s if stall_s is not None else pol.get("rotation_stall_alert_s", 300))
    st_path = q / ROTATION_STATE_FILE
    if not st_path.is_file():
        return []
    stalled: list[str] = []
    with _file_lock(q, timeout_s=5.0):
        st = _load_rotation_state(q)
        changed = False
        now = _now()
        for key, rec in list((st.get("rotations") or {}).items()):
            if not isinstance(rec, dict):
                continue
            status = str(rec.get("status") or "")
            if status == "completed":
                continue
            role = str(rec.get("role") or "default")
            target = str(rec.get("target") or key.split(":")[0])
            new_cid = str(rec.get("new_cid") or "")
            from_cid = str(rec.get("from_cid") or "")
            if new_cid:
                ok, how = _is_successor_ready(role, target, new_cid, q, from_cid=from_cid)
                if ok:
                    rec["status"] = "completed"
                    rec["ready_via"] = how
                    rec["completed_at"] = _iso_now()
                    rec["updated_at"] = _iso_now()
                    changed = True
                    continue
            # If current binding already moved to a newer window other than from_cid, mark superseded
            cur_bound = _current_bound_cid(role, target, q)
            if cur_bound and from_cid and cur_bound.lower() != from_cid.lower():
                rec["status"] = "completed"
                rec["ready_via"] = f"superseded_by:{cur_bound[:8]}"
                rec["completed_at"] = _iso_now()
                rec["updated_at"] = _iso_now()
                changed = True
                continue
            age_s = now - float(rec.get("created_ts") or 0.0)
            if status == "failed" or age_s >= limit_s:
                stalled.append(
                    f"{target}({from_cid[:8]}->{new_cid[:8] or 'none'}:{status}:{int(age_s)}s)"
                )
        if changed:
            _atomic_json(st_path, st)
    return stalled


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared role-based context watermarks & zero-gap rotation")
    ap.add_argument("--queue-dir", default="", help="Override offline-queue directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check current/given conversation against its role watermark")
    p_chk.add_argument("--cid", default=os.environ.get("ANTIGRAVITY_CONVERSATION_ID", ""))
    p_chk.add_argument("--role", default="")
    p_chk.add_argument("--json", action="store_true")

    p_rot = sub.add_parser("rotate", help="Idempotently spawn successor conversation and wait for READY")
    p_rot.add_argument("--role", default="")
    p_rot.add_argument("--target", default="")
    p_rot.add_argument("--from-cid", default=os.environ.get("ANTIGRAVITY_CONVERSATION_ID", ""))
    p_rot.add_argument("--handover", default="")
    p_rot.add_argument("--title", default="")
    p_rot.add_argument("--extra-prompt", default="")
    p_rot.add_argument("--wait-ready", type=int, default=120)

    p_ack = sub.add_parser("ack-ready", help="Record explicit READY receipt from successor conversation")
    p_ack.add_argument("--role", required=True)
    p_ack.add_argument("--target", required=True)
    p_ack.add_argument("--from-cid", required=True)
    p_ack.add_argument("--cid", default=os.environ.get("ANTIGRAVITY_CONVERSATION_ID", ""))

    sub.add_parser("status", help="Show active policy table and any stalled rotations")

    args = ap.parse_args(argv)
    qdir = Path(args.queue_dir).resolve() if args.queue_dir else DEFAULT_QUEUE_DIR

    if args.cmd == "check":
        res = evaluate_cid_watermark(args.cid, qdir=qdir, role_hint=args.role or None)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            tok_s = f"{res['tokens']:,d}" if res["tokens"] is not None else "n/a"
            print(
                f"WATERMARK level={res['level']} role={res['role']} tag={res['tag']} "
                f"tokens={tok_s} soft={res['soft']:,d} hard={res['hard']:,d} kb={res['kb']}"
            )
        return 0 if res["level"] == "OK" else (2 if res["level"] == "SOFT" else 5)

    if args.cmd == "rotate":
        if not args.from_cid:
            print("ROTATE_ERR: --from-cid or ANTIGRAVITY_CONVERSATION_ID required", file=sys.stderr)
            return 2
        role = args.role
        target = args.target
        if not role or not target:
            r_role, _, r_target = resolve_cid_identity(args.from_cid, qdir)
            role = role or r_role
            target = target or r_target
        res = rotate_conversation(
            role=role,
            target=target,
            from_cid=args.from_cid,
            handover_path=args.handover,
            title=args.title,
            extra_prompt=args.extra_prompt,
            wait_ready_s=args.wait_ready,
            qdir=qdir,
        )
        print(json.dumps(res, ensure_ascii=False))
        if res["status"] == "READY":
            print(f"ROTATE_READY target={res['target']} old_cid={res['from_cid'][:8]} new_cid={res['new_cid']} via={res['ready_via']}")
            return 0
        if res["status"] == "PENDING_RECOVERY":
            print(
                f"ROTATE_PENDING_RECOVERY target={res['target']} old_cid={res['from_cid'][:8]} new_cid={res['new_cid']}: "
                "候任窗尚未确认接管，旧窗禁止提前停机退出，请保持最低限度收果/运维并待守护核查。",
                file=sys.stderr,
            )
            return 3
        print(f"ROTATE_FAILED target={res['target']} err={res.get('error')}", file=sys.stderr)
        return 1

    if args.cmd == "ack-ready":
        if not args.cid:
            print("ROTATE_ACK_ERR: --cid or ANTIGRAVITY_CONVERSATION_ID required", file=sys.stderr)
            return 2
        res = ack_ready(args.role, args.target, args.from_cid, args.cid, qdir=qdir)
        print(f"ROTATE_ACK_READY target={res['target']} new_cid={res['new_cid']}")
        return 0

    if args.cmd == "status":
        pol = load_policy(qdir)
        stalled = check_stalled_rotations(qdir)
        print(json.dumps({"policy": pol, "stalled_rotations": stalled}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
