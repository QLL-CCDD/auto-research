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
import hashlib
import json
import os
from pathlib import Path
import re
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
LOGS = "gpt_bridge_logs"

VERDICTS = ("OK", "ISSUES", "BLOCKED", "DONE")
KINDS = ("cross_check", "validate", "branch_run", "analyze")
READONLY_KINDS = ("cross_check", "analyze")
DEFAULTS = {
    "enabled": True,
    "codex": "",
    "model": "gpt-6.3-astra",
    "effort": "high",
    "workdir": str(REPO.parent),
    "repo": str(REPO),
    "timeout_s": 6 * 3600,
    "max_parallel": 2,
    "max_attempts": 2,
    "topic_branch_budget_cap_gpuh": 6.0,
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
            h.update(hashlib.sha256(full.read_bytes()).hexdigest().encode("ascii"))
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


def validate_contract(req_path: Path, parsed: dict, msg: dict, cfg: dict, state: dict) -> tuple[bool, list[str], dict]:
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
    for ev_item in ev_list:
        ok_p, _, err_p = _safe_under_roots(str(ev_item), allowed_roots)
        if not ok_p:
            errors.append(err_p)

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

    if kind in READONLY_KINDS:
        if budget > 0 or meta.get("allow_gpu") is True:
            errors.append(f"{kind} is read-only and must have budget_gpuh=0 (got {budget})")
        if meta.get("allow_write") is True:
            errors.append(f"{kind} is read-only; workspace write not allowed")
        if kind == "cross_check":
            # Prevent submitter self-review if reviewer matches author/executor
            if meta.get("executor") and str(meta["executor"]).strip() == sender_meta:
                errors.append("cross_check forbids executor self-review")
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
        if iso_dir and (".." in Path(iso_dir).parts or iso_dir.strip().lower() in ("main", "origin/main")):
            errors.append(f"branch_run invalid branch/workdir: {iso_dir}")
        if allow_gpu and budget <= 0:
            errors.append("branch_run with allow_gpu=true requires budget_gpuh > 0")
        if budget > 0 and meta.get("allow_gpu") is False:
            errors.append("branch_run has budget_gpuh > 0 while allow_gpu=false (separate code-write vs GPU auth)")
        if not allow_write and (allow_gpu or budget > 0):
            errors.append("branch_run with allow_write=false enforces read-only sandbox and forbids GPU dispatch (budget_gpuh must be 0)")
        # Cumulative shared branch budget cap across all branch_run jobs of the same topic
        shared_cap = float(meta.get("shared_budget_cap") or cfg.get("topic_branch_budget_cap_gpuh", 6.0))
        used_budget = 0.0
        for rk, rec in (state.get("by_request_key") or {}).items():
            if rk == rid:
                continue
            if rec.get("topic") == topic and rec.get("kind") == "branch_run" and rec.get("status") != "rejected":
                used_budget += float(rec.get("budget_gpuh") or 0.0)
        if budget > 0 and used_budget + budget > shared_cap + 1e-9:
            errors.append(f"branch_run cumulative topic budget exceeded: used={used_budget:.2f} + req={budget:.2f} > cap={shared_cap:.2f} GPUh")

    ev_digest = compute_evidence_digest(meta, body, req_path, repo_root)
    # P0-09: duplicate request key with different evidence_digest MUST be rejected
    existing_rk = (state.get("by_request_key") or {}).get(rid)
    if existing_rk and existing_rk.get("evidence_digest") and existing_rk["evidence_digest"] != ev_digest:
        errors.append(f"DUPLICATE_KEY_CONTENT_MISMATCH: request id={rid} already bound to digest {existing_rk['evidence_digest'][:12]}")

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
    }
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

BRIEF = """这是一份来自 Antigravity 的明确交接（委托）。你是 auto-research 的 GPT 执行与审查执行端，按你自己的规则（AGENTS.override.md）办理。
先进入仓库 {repo}。严格遵守权限合同：kind={kind}、sandbox={sandbox}、allow_gpu={allow_gpu}、budget_gpuh={budget_gpuh}。

- 委托文件：{req}
- 本轮隔离尝试目录：{attempt_dir}（attempt_id={attempt_id}）
- 回执要求：
  - {write_instruction}
  - 核心 JSON 字段（kind/attempt_id/evidence_digest 由宿主自动绑定，若自填须与本单一致）：
    {{"id": "{rid}", "verdict": "OK|ISSUES|BLOCKED|DONE", "summary": "一句话", "findings": [{{"claim": "", "evidence": "路径#行或键", "severity": "fatal|major|minor"}}], "next": [""], "artifacts": [""], "gpuh": 0.0}}
  - **禁止自己调用 ar_mail send 或 ar_mail ack**！宿主核对本轮隔离产物后唯一发信并 ack。
- {gpu_instruction}
- 无法完成时返回 verdict=BLOCKED，summary 写清缺项；未知成本时 gpuh 填 null。

==== 委托全文 ====
{text}
"""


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
                             capture_output=True, text=True, timeout=30).stdout.strip()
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
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    for m in re.finditer(r"```json\s*(\{.*?\})\s*```", s, re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def _has_active_gpu_work(topic: str, rid: str) -> list[str]:
    """P0-09: before retrying after timeout/crash, check if gpu_tasks.json still holds active work for this request."""
    store = QUEUE_DIR / "gpu_tasks.json"
    if not store.is_file():
        return []
    try:
        d = json.loads(store.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ["gpu_tasks_unreadable"]
    active = []
    for t in d.get("tasks", []):
        if t.get("status") in ("running", "pending") and t.get("lane") == "gpt":
            if t.get("topic") == topic or (rid and rid in str(t.get("note") or "")) or (rid and rid in str(t.get("argv_task") or "")):
                active.append(f"{t['id']}:{t['status']}@{t.get('node') or '-'}")
    return active


def cmd_run(a) -> int:
    cfg_info = load_config_info()
    if not cfg_info["ok"] or cfg_info["status"] == "disabled":
        return 2
    cfg = cfg_info["config"]
    cfg["codex"] = resolve_codex(cfg)
    st = _state()
    job = st["jobs"].get(a.mail)
    if not job:
        return 2
    req = Path(job["request"])
    contract = job["contract"]
    attempt_id = job["attempt_id"]
    attempt_dir = req.parent / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)
    r = parse_request(req)
    rid = contract["id"]
    kind = contract["kind"]

    is_readonly = (contract.get("sandbox_mode") == "read-only") or (kind in READONLY_KINDS)
    if is_readonly:
        write_instruction = (
            f"你是只读模式（read-only），不可修改仓库。请将最终回复直接输出为一个 JSON 对象（或 ```json ... ``` 代码块），"
            f"由宿主自动绑定本轮机器字段并代为写入 `{req.parent}\\reply.json` 和 `reply.md`。"
        )
        gpu_instruction = "严禁提交任何用卡任务或修改任何文件。"
    else:
        write_instruction = (
            f"完成后必须将无 BOM UTF-8 回执写入本轮隔离目录 `{attempt_dir}\\reply.json` 和 `{attempt_dir}\\reply.md`。"
            f"不要覆写上层旧 reply.json（由宿主核验后统一晋升）。"
        )
        gpu_instruction = (
            f"用卡（仅 allow_gpu=True 时）：在 AUTO_RESEARCH_MODE=explore 下调用 "
            f"`python -X utf8 {QUEUE_DIR}\\gpu_queue.py submit --lane gpt --topic {contract['topic']} --note {rid} -- ...`；"
            f"仅可在指定隔离目录/分支 `{contract.get('isolated_workdir')}` 内修改，严禁改原 results/ 或推 main。"
        )

    brief = BRIEF.format(
        repo=cfg["repo"], kind=kind, sandbox=contract["sandbox_mode"],
        allow_gpu=contract["allow_gpu"], budget_gpuh=contract["budget_gpuh"],
        req=req, attempt_dir=attempt_dir, attempt_id=attempt_id,
        write_instruction=write_instruction, gpu_instruction=gpu_instruction,
        rid=rid, ev_digest=contract["evidence_digest"], text=r["text"][:12000],
    )
    logs = QUEUE_DIR / LOGS
    logs.mkdir(parents=True, exist_ok=True)
    last_msg_path = attempt_dir / "last_message.txt"

    argv = [cfg["codex"], "-a", "never", "exec", "-m", cfg["model"],
            "-c", f'model_reasoning_effort="{cfg["effort"]}"', "-C", cfg["workdir"], "--skip-git-repo-check",
            "--sandbox", contract["sandbox_mode"], "--output-last-message", str(last_msg_path)]
    if contract["sandbox_mode"] == "workspace-write":
        argv += ["-c", f"sandbox_workspace_write.network_access={'true' if contract['network_access'] else 'false'}",
                 "--add-dir", str(QUEUE_DIR), "--add-dir", cfg["repo"], "--add-dir", str(attempt_dir)]
    else:
        # Read-only kinds: no workspace write, no network escalation
        argv += ["--add-dir", cfg["repo"], "--add-dir", str(req.parent)]
    argv += ["--json", "-"]

    env = dict(os.environ, AUTO_RESEARCH_MODE="explore", AUTO_RESEARCH_QUEUE_DIR=str(QUEUE_DIR), PYTHONUTF8="1")
    with open(logs / f"{a.mail}.log", "ab") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {job['attempts']} ({attempt_id}) sandbox={contract['sandbox_mode']}\n".encode())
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
                rep = json.loads(p.read_text(encoding="utf-8-sig"))
                break
            except (OSError, ValueError):
                return None
    is_readonly = (contract.get("sandbox_mode") == "read-only") or (contract.get("kind") in READONLY_KINDS)
    if rep is None and is_readonly:
        lm = attempt_dir / "last_message.txt"
        if lm.is_file():
            rep = _extract_json_from_text(lm.read_text(encoding="utf-8-sig"))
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


def _finish(mid: str, rc: int) -> None:
    cfg = config()
    st = _state()
    job = st["jobs"][mid]
    req = Path(job["request"])
    contract = job["contract"]
    rid = contract["id"]
    attempt_id = job["attempt_id"]
    attempt_dir = req.parent / "attempts" / attempt_id

    # Non-zero exit code NEVER counts as valid success even if a partial reply.json exists
    rep = _valid_attempt_reply(attempt_dir, contract, attempt_id) if rc == 0 else None

    if rep is None:
        # P0-09: timeout / lost runner -> check active GPU queue work BEFORE any retry!
        active_gpu = _has_active_gpu_work(contract["topic"], rid)
        if active_gpu or (rc == -9 and contract["allow_gpu"]):
            reason = (f"timeout/lost with active or uncertain GPU work ({', '.join(active_gpu) or 'gpu_allowed_timeout'}); "
                      f"suspended for reconciliation without re-dispatch")
            def hold_reconcile(s):
                s["jobs"][mid].update(status="reconcile_needed", rc=rc, pid=None, note=reason)
                s["by_request_key"][rid].update(status="reconcile_needed", note=reason)
            _mutate(hold_reconcile)
            return

        if job["attempts"] < int(cfg["max_attempts"]):
            def mark_retry(s):
                s["jobs"][mid].update(status="retry", rc=rc, pid=None, not_before=_now() + 300)
                s["by_request_key"][rid].update(status="retry")
            _mutate(mark_retry)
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
    # Atomically promote verified reply to request dir
    _atomic(req.parent / "reply.json", rep)
    md_src = attempt_dir / "reply.md"
    if md_src.is_file():
        (req.parent / "reply.md").write_text(md_src.read_text(encoding="utf-8-sig"), encoding="utf-8")
    else:
        (req.parent / "reply.md").write_text(f"# {rep['verdict']}\n\n{rep.get('summary', '')}\n", encoding="utf-8")

    _deliver_reply_and_ack(mid, _state()["jobs"][mid], rep, req.parent)

    def mark_done(s):
        s["jobs"][mid].update(status="done", verdict=rep["verdict"], rc=rc, pid=None, ended=_now())
        s["by_request_key"][rid].update(status="done", verdict=rep["verdict"], ended=_now())
    _mutate(mark_done)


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
        return [f"INBOX_ERR {type(exc).__name__}: {exc}"]

    st = _state()
    jobs = st["jobs"]
    # 1) Complete interrupted post-reply ack or recover lost runners
    for mid, j in list(jobs.items()):
        if j.get("status") == "done" and j.get("reply_sent") and not j.get("mail_acked"):
            try:
                ar_mail.ack("gpt", [mid], note="deferred ack recovery", qdir=QUEUE_DIR)
            except (FileNotFoundError, ValueError):
                pass
            _mutate(lambda s, mid=mid: s["jobs"][mid].update(mail_acked=True))
            events.append(f"ACK_RECOVERED {mid}")
        elif j.get("status") == "running" and not _pid_alive(j.get("pid")) and _now() - j.get("started", 0) > 60:
            _finish(mid, -1)
            events.append(f"RUNNER_LOST {mid}")

    st = _state()
    jobs = st["jobs"]
    by_rk = st["by_request_key"]
    running = sum(1 for j in jobs.values() if j["status"] == "running")

    for m in mails:
        if m.get("corrupt") or not is_request(m):
            continue
        mid = m["id"]
        j = jobs.get(mid)
        if j:
            if j["status"] in ("running", "done", "reconcile_needed"):
                if j["status"] == "done" and not j.get("mail_acked"):
                    try:
                        ar_mail.ack("gpt", [mid], note="already done", qdir=QUEUE_DIR)
                    except (FileNotFoundError, ValueError):
                        pass
                    _mutate(lambda s, mid=mid: s["jobs"][mid].update(mail_acked=True))
                continue
            if j["status"] == "retry" and _now() < j.get("not_before", 0):
                continue
        if running >= int(cfg["max_parallel"]):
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

        ok_c, errs_c, contract = validate_contract(req, parsed, m, cfg, st)
        if not ok_c:
            _reject_before_spawn(mid, m, req, contract["id"], contract["kind"], contract["topic"], errs_c)
            events.append(f"CONTRACT_BLOCKED {mid}")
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
            s["jobs"][m["id"]] = dict(
                request=str(req), sender=m.get("from", ""), subject=m.get("subject", ""),
                status="running", attempts=attempt_num, attempt_id=attempt_id,
                contract=contract, started=_now(), pid=-1, reply_sent=False, mail_acked=False,
            )
            s["by_request_key"][rid] = dict(
                primary_mail=m["id"], topic=contract["topic"], kind=contract["kind"],
                budget_gpuh=contract["budget_gpuh"], evidence_digest=contract["evidence_digest"],
                status="running", attempt_id=attempt_id,
            )
        _mutate(start)
        st = _state()
        by_rk = st["by_request_key"]
        pid = spawn(mid)
        _mutate(lambda s, mid=mid, pid=pid: s["jobs"][mid].update(pid=pid))
        running += 1
        events.append(f"STARTED {mid} pid={pid} kind={contract['kind']} sandbox={contract['sandbox_mode']}")

    # P0-07: write heartbeat ONLY to HEARTBEAT_FILE (NEVER touches CONFIG_FILE or LEGACY_FILE!)
    _atomic(QUEUE_DIR / HEARTBEAT_FILE, dict(
        at=_now(), pid=os.getpid(), status="ok", running=running,
        reconcile_needed=sum(1 for j in _state()["jobs"].values() if j.get("status") == "reconcile_needed"),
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
    a = ap.parse_args(argv)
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
