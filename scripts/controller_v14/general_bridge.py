"""Read-only integration with the existing GPT Bridge host."""

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from plan_gate import read_object
from plan_strategy import digest


ATTEMPT = re.compile(r"a[1-9]\d*_[a-f0-9]{8}\Z")
EXECUTION_ROUTE = "astra_high_v1"
MOTHER_PLAN = "astra_mother_v1"


HARVEST_INFRA_STATUSES = frozenset({"infrastructure", "not_run", "failed", "stop_frozen"})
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
HARVEST_WALL_KEYS = ("wall_seconds", "wall_s", "elapsed")
HARVEST_CPU_KEYS = ("cpu_seconds", "cpu_s")


def is_valid_science_harvest_status(status, *, has_science_payload=False):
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


def _safe_finite_float(val):
    import math
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _extract_harvest_wall_seconds(hobj, *, strict=False, exc_cls=ValueError, label="harvest"):
    """Extract conservative max positive finite wall duration across supported top-level keys."""
    if not isinstance(hobj, dict):
        return 0.0
    vals = []
    for key in HARVEST_WALL_KEYS:
        if key not in hobj:
            continue
        raw = hobj[key]
        if raw is None:
            continue
        fv = _safe_finite_float(raw)
        if fv is None or fv < 0.0:
            if strict:
                raise exc_cls(f"{label} has invalid non-finite or negative {key}={raw!r}")
            continue
        if fv > 0.0:
            vals.append(fv)
    return max(vals) if vals else 0.0


def _validate_harvest_cpu_seconds(hobj, *, strict=False, exc_cls=ValueError, label="harvest"):
    """Fail-closed validation of cpu_seconds/cpu_s aliases matching host semantics."""
    if not isinstance(hobj, dict):
        return None
    vals = []
    for key in HARVEST_CPU_KEYS:
        if key not in hobj:
            continue
        raw = hobj[key]
        if raw is None:
            continue
        fv = _safe_finite_float(raw)
        if fv is None or fv < 0.0:
            if strict:
                raise exc_cls(f"{label} has invalid non-finite or negative {key}={raw!r}")
            continue
        vals.append(fv)
    return max(vals) if vals else None


def _extract_attempt_wall_bounds(row, *, exc_cls=ValueError, label="row", strict_record_dicts=False):
    """Parse history and attempt_records into (positive_rec_walls, prior_rec_walls, non_resumed_prior_walls)."""
    raw_hist = row.get("history")
    if raw_hist is not None and not isinstance(raw_hist, list):
        raise exc_cls(f"{label} has malformed history")
    has_unbound_retry = any(
        (not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False)
        for ev in (raw_hist or [])
    )
    recs = row.get("attempt_records") or []
    if not isinstance(recs, list):
        raise exc_cls(f"{label} has malformed attempt_records")
    raw_att = row.get("attempts")
    cur_att = raw_att if type(raw_att) is int and raw_att > 0 else None
    positive_rec_walls = []
    prior_rec_walls = []
    non_resumed_prior_walls = []
    for r_idx, r in enumerate(recs):
        if not isinstance(r, dict):
            if strict_record_dicts:
                raise exc_cls(f"{label} has invalid attempt_record")
            continue
        rw_f = _safe_finite_float(r.get("wall_s"))
        if rw_f is None or rw_f <= 0.0:
            continue
        positive_rec_walls.append(rw_f)
        r_att = r.get("attempt")
        is_final = (
            r_idx == len(recs) - 1
            and cur_att is not None
            and type(r_att) is int
            and r_att == cur_att
        )
        if not is_final:
            prior_rec_walls.append(rw_f)
            if not (r.get("resumed") is True and not has_unbound_retry):
                non_resumed_prior_walls.append(rw_f)
    return positive_rec_walls, prior_rec_walls, non_resumed_prior_walls


class ResourceCostMismatch(ValueError):
    """Raised when self-reported execution GPU cost conflicts with gpu_tasks.json."""
    pass


def load_host(repository, *, prefer_deployed=True):
    if prefer_deployed:
        queue = Path(os.environ.get("AUTO_RESEARCH_QUEUE_DIR") or repository.parent / "offline-queue")
        deployed = queue / "gpt_bridge_host.py"
        path = deployed if deployed.is_file() else repository / "scripts" / "offline_queue" / "gpt_bridge_host.py"
    else:
        path = repository / "scripts" / "offline_queue" / "gpt_bridge_host.py"
    spec = importlib.util.spec_from_file_location("general_existing_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_queue_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("original deployed GPU queue code could not be loaded")
    module = importlib.util.module_from_spec(spec)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def load_queue(directory, repository, *, require_deployed=True):
    path = directory / "gpu_queue.py"
    if require_deployed and not path.is_file():
        raise ValueError("original deployed GPU queue entry point is missing")
    if path.is_file() and path.resolve() == path:
        queue = load_queue_file(path, "general_deployed_gpu_queue")
        if require_deployed and (queue.QUEUE_DIR.resolve() != directory or queue.REPO_ROOT.resolve() != repository):
            raise ValueError("deployed GPU queue is bound to a different store or repository")
        return queue
    if require_deployed:
        raise ValueError("original deployed GPU queue entry point is redirected")
    from controller_paths import find_repo_root
    source = find_repo_root(Path(__file__).resolve().parent) / "scripts" / "offline_queue" / "gpu_queue.py"
    queue = load_queue_file(source, "general_gpu_queue_paths")
    queue.REPO_ROOT = repository
    return queue


def reservation_path(queue, argv):
    output = queue._local_json(argv)
    return output.with_name(output.name + ".pending") if output else None


_STD_BRIDGE_RK_RE = re.compile(r"^NV[1-9]\d*-\d{2,}-general-[a-z]+-\d{4,}-[0-9a-f]{10}$")
_STD_BRIDGE_RK_FIND_RE = re.compile(r"(?<![\w-])NV[1-9]\d*-\d{2,}-general-[a-z]+-\d{4,}-[0-9a-f]{10}(?![\w-])")


def _note_is_ambiguous_for_request(note, request, known_requests=None):
    note_s = str(note or "")
    if not note_s:
        return False
    for hit in _STD_BRIDGE_RK_FIND_RE.findall(note_s):
        if hit != request:
            return True
    if known_requests:
        for other in known_requests:
            if isinstance(other, str) and other and other != request and other in note_s:
                if re.search(r"(?<![\w-])" + re.escape(other) + r"(?![\w-])", note_s):
                    return True
    return False


def queue_row_belongs_to(row, request, *, known_requests=None):
    if not isinstance(row, dict):
        return False
    av = str(row.get("argv_task") or "").strip()
    cg = row.get("codex_general")
    cgr = str(cg.get("request") or "").strip() if isinstance(cg, dict) else ""
    if av == request or cgr == request:
        return True
    if cgr:
        return False
    if av and (_STD_BRIDGE_RK_RE.fullmatch(av) or (known_requests is not None and av in known_requests)):
        return False
    return bool(re.search(r"(?<![\w-])" + re.escape(request) + r"(?![\w-])", str(row.get("note", ""))))


def request_bytes(meta, body):
    def value(entry):
        if isinstance(entry, (list, bool)):
            return json.dumps(entry, ensure_ascii=False)
        text = str(entry)
        if not text or "\n" in text or "\r" in text:
            raise ValueError("invalid GPT Bridge front-matter value")
        return text

    front = "\n".join(f"{key}: {value(entry)}" for key, entry in meta.items())
    raw = f"---\n{front}\n---\n{body.strip()}\n".encode("utf-8")
    if len(raw) > 4096:
        raise ValueError("GPT Bridge request exceeds 4 KB; freeze details in its evidence packet")
    return raw


class Bridge:
    def __init__(self, repository, host=None, state_path=None, configuration=None):
        self.repository = repository
        self.host = host or load_host(repository)
        self.state_path = state_path or self.host.QUEUE_DIR / self.host.STATE
        self.configuration = configuration

    def state(self, *, required=False):
        try:
            return read_object(self.state_path.read_bytes())
        except FileNotFoundError:
            if required:
                raise ValueError("GPT Bridge host state is missing; reconcile original delivery") from None
            return {}

    def config(self):
        if self.configuration is not None:
            return self.configuration
        info = self.host.load_config_info()
        if not info["ok"] or info["status"] == "disabled":
            raise ValueError("existing GPT Bridge is disabled or has invalid configuration")
        return dict(info["config"], repo=str(self.repository))

    def inspect(self, path, direction, *, local=False):
        parsed = self.host.parse_request(path)
        meta = parsed["meta"]
        ok, errors, contract = self.host.validate_contract(
            path, parsed, {"from": direction, "subject": f"[GPT委托][{meta['kind']}] {meta['topic']}"},
            self.config(), self.state(), **({"local": True} if local else {}))
        if not ok:
            raise ValueError("existing GPT Bridge contract rejected: " + "; ".join(errors))
        route = contract["route"]
        if meta["kind"] in {"analyze", "cross_check"}:
            matches = (route["profile"], route["model"], route["effort"]) == (
                "astra_high_analysis", "gpt-6.3-astra", "high")
        elif "execution_route" in meta:
            expected_profile = "astra_high_run_only" if meta.get("task_mode") == "run_only" else "astra_high_coding"
            matches = (
                meta["execution_route"] == contract.get("execution_route") == EXECUTION_ROUTE
                and (route["profile"], route["model"], route["effort"])
                == (expected_profile, "gpt-6.3-astra", "high")
            )
        else:
            matches = (route["model"], route["effort"]) == ("gpt-6.2-sol", "high")
        if not matches:
            raise ValueError("existing GPT Bridge contract resolved to the wrong model profile")
        return contract

    def _l40s_jobs_are_terminal(self, job_ids):
        """Verify every exact remote job ID against the deployed L40S queue's status rows."""
        queue = self.state_path.parent
        l40s_mod_path = queue / "l40s_exec.py"
        watcher_path = queue / "wait_job_done.py"
        if not all(path.is_file() for path in (l40s_mod_path, watcher_path)):
            return False
        try:
            mod = load_queue_file(l40s_mod_path, "general_l40s_exec_probe")
            watcher = load_queue_file(watcher_path, "general_l40s_queue_format")
            out = mod.run_remote(watcher.L40S_STATUS_CMD, timeout=20)
        except Exception:
            return False
        states = {job: [] for job in job_ids}
        for line in str(out or "").splitlines():
            matched = watcher.QUEUE_LINE_RE.match(line)
            if matched and matched[3] in states:
                states[matched[3]].append(matched[1].lower())
        return all(len(matches) == 1 and matches[0] in {"done", "failed", "cancelled"}
                   for matches in states.values())

    def _row_is_verified_zero_cost_cancelled(self, row, request_id=None):
        if row.get("status") != "cancelled" or row.get("reconcile_needed") is True:
            return False
        if row.get("runner_pid") is not None:
            return False
        argv = row.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(token, str) for token in argv):
            return False
        options = [part.split("=", 1)[0] for part in argv]
        if any(options.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json", "--task")):
            return False
        if request_id is not None:
            av_task = str(row.get("argv_task") or "").strip()
            cg = row.get("codex_general")
            if cg is not None and not isinstance(cg, dict):
                return False
            cg_req = str(cg.get("request") or "").strip() if isinstance(cg, dict) else ""
            if cg_req and cg_req != request_id:
                return False
            bstate_c = self.state()
            by_rk_c = bstate_c.get("by_request_key")
            jobs_c = bstate_c.get("jobs")
            is_custom_slug = False
            is_note_only = False
            if av_task and av_task != request_id:
                if (cg_req or (isinstance(by_rk_c, dict) and av_task in by_rk_c)
                        or bool(_STD_BRIDGE_RK_RE.fullmatch(av_task))
                        or not queue_row_belongs_to(row, request_id, known_requests=(by_rk_c if isinstance(by_rk_c, dict) else None))
                        or _note_is_ambiguous_for_request(row.get("note"), request_id, (by_rk_c if isinstance(by_rk_c, dict) else None))):
                    return False
                is_custom_slug = True
            elif not av_task and not cg_req:
                known_c = by_rk_c if isinstance(by_rk_c, dict) else None
                if (not queue_row_belongs_to(row, request_id, known_requests=known_c)
                        or _note_is_ambiguous_for_request(row.get("note"), request_id, known_c)):
                    return False
                is_note_only = True
            if isinstance(cg, dict):
                cg_att = str(cg.get("attempt") or "").strip()
                if cg_att:
                    if not isinstance(by_rk_c, dict) or not isinstance(jobs_c, dict):
                        return False
                    rk_c = by_rk_c.get(request_id)
                    if not isinstance(rk_c, dict) or rk_c.get("attempt_id") != cg_att:
                        return False
                    mid_c = rk_c.get("primary_mail")
                    job_c = jobs_c.get(mid_c) if isinstance(mid_c, str) else None
                    if not isinstance(job_c, dict) or job_c.get("attempt_id") != cg_att:
                        return False
            expected_task_tok = av_task if is_custom_slug else request_id
            for idx_a, tok_a in enumerate(argv):
                if tok_a == "--task":
                    if is_note_only or idx_a + 1 >= len(argv) or argv[idx_a + 1].strip() != expected_task_tok:
                        return False
                elif tok_a.startswith("--task="):
                    if is_note_only or tok_a.split("=", 1)[1].strip() != expected_task_tok:
                        return False
        queue = load_queue(self.state_path.parent, self.repository, require_deployed=False)
        output = queue._local_json(argv)
        pending = reservation_path(queue, argv)
        if output is None or os.path.lexists(output) or os.path.lexists(pending):
            return False
        history = row.get("history")
        records, attempts = row.get("attempt_records"), row.get("attempts")
        actual = row.get("actual_gpuh")
        actual_f = _safe_finite_float(actual) if "actual_gpuh" in row else 0.0
        if "actual_gpuh" in row and (actual_f is None or actual_f != 0.0):
            return False
        if (not isinstance(history, list) or not all(isinstance(entry, dict) for entry in history)
                or not isinstance(records, list) or not all(isinstance(entry, dict) for entry in records)
                or type(attempts) is not int or attempts < 0 or row.get("resume_attempt")):
            return False
        no_exec_or_dispatch = (
            all(row.get(key) in (None, "") for key in ("node", "runner_pid", "started_at", "remote_job_id", "result_sha256"))
            and not records
            and not any(entry.get("ev") in {"dispatch", "exit", "runner_lost", "retry"} for entry in history)
        )
        # Monitor-verified pre-remote upload cancellation (never entered remote queue, zero output, zero reservation, actual_gpuh == 0.0).
        if (row.get("confirmed_never_entered_remote") is True
                and "actual_gpuh" in row and actual_f == 0.0
                and no_exec_or_dispatch
                and any(entry.get("ev") == "cancel" and entry.get("by") == "monitor" for entry in history)):
            return True
        # Objective never-dispatched cancellation: 0 attempts, never assigned to any node/pid/start time, no attempt
        # records, no output/reservation, no remote_job_id/result_sha256, and explicit confirmed cancellation.
        if attempts == 0:
            return (no_exec_or_dispatch
                    and any(entry.get("ev") == "cancel" and entry.get("confirmed_stopped") is True
                            for entry in history))
        est_f, vram_raw = _safe_finite_float(row.get("est_gpuh")), row.get("vram_mib")
        # Require explicit numeric zeros; missing/null telemetry is NEVER treated as zero cost.
        if est_f is None or est_f != 0.0:
            return False
        if type(vram_raw) is not int or vram_raw != 0:
            return False
        if ("actual_gpuh" not in row or actual_f != 0.0 or len(records) != attempts
                or sorted(record.get("attempt") for record in records if type(record.get("attempt")) is int)
                != list(range(1, attempts + 1))):
            return False
        job_ids = set()
        for record in records:
            job = record.get("remote_job_id")
            if (record.get("node") != "l40s-1" or not isinstance(job, str)
                    or not re.fullmatch(r"p\d+_[A-Za-z0-9_-]+", job) or job in job_ids):
                return False
            job_ids.add(job)
        return self._l40s_jobs_are_terminal(job_ids)

    def _row_is_verified_zero_cost_pre_staging_failed(self, row, request_id=None):
        """Allow zero-cost archival past a pre-staging failed GPU queue row ONLY with strict monitor zero-cost audit proof."""
        if not isinstance(row, dict):
            return False
        if not isinstance(request_id, str) or not request_id.strip():
            return False
        tid = str(row.get("id") or "").strip()
        if not tid:
            return False
        if row.get("status") != "failed" or row.get("reconcile_needed") is True:
            return False
        if row.get("runner_pid") is not None or row.get("resume_attempt") not in (None, ""):
            return False
        if (row.get("remote_job_id") not in (None, "") or row.get("remote_attempt") not in (None, "")
                or row.get("result_sha256") not in (None, "")):
            return False
        rc_val = row.get("rc")
        if type(rc_val) is not int or rc_val == 0:
            return False
        if "actual_gpuh" not in row:
            return False
        actual_f = _safe_finite_float(row.get("actual_gpuh"))
        if actual_f is None or actual_f != 0.0:
            return False
        # Strict exact request & Bridge attempt ownership (never allow foreign or substring-only rows)
        if str(row.get("argv_task") or "").strip() != request_id:
            return False
        cg = row.get("codex_general")
        if not isinstance(cg, dict) or str(cg.get("request") or "").strip() != request_id:
            return False
        cg_att = str(cg.get("attempt") or "").strip()
        if not cg_att or not ATTEMPT.fullmatch(cg_att):
            return False
        bstate = self.state()
        by_rk = bstate.get("by_request_key")
        jobs_map = bstate.get("jobs")
        if not isinstance(by_rk, dict) or not isinstance(jobs_map, dict):
            return False
        rk_row = by_rk.get(request_id)
        if not isinstance(rk_row, dict):
            return False
        br_att = str(rk_row.get("attempt_id") or "").strip()
        if not br_att or br_att != cg_att:
            return False
        mid = rk_row.get("primary_mail")
        job_row = jobs_map.get(mid) if isinstance(mid, str) else None
        if not isinstance(job_row, dict) or job_row.get("attempt_id") != br_att:
            return False
        argv = row.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(token, str) for token in argv):
            return False
        options = [part.split("=", 1)[0] for part in argv]
        if any(options.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json", "--task")):
            return False
        saw_task_flag = False
        for i, tok in enumerate(argv):
            if tok == "--task":
                if i + 1 >= len(argv) or argv[i + 1].strip() != request_id:
                    return False
                saw_task_flag = True
            elif tok.startswith("--task="):
                if tok.split("=", 1)[1].strip() != request_id:
                    return False
                saw_task_flag = True
        if not saw_task_flag:
            return False
        queue = load_queue(self.state_path.parent, self.repository, require_deployed=False)
        output = queue._local_json(argv)
        pending = reservation_path(queue, argv)
        if output is None or pending is None or os.path.lexists(output) or os.path.lexists(pending):
            return False
        records, attempts = row.get("attempt_records"), row.get("attempts")
        if (type(attempts) is not int or attempts < 1
                or not isinstance(records, list) or len(records) != attempts
                or not all(isinstance(rec, dict) for rec in records)):
            return False
        if sorted(rec.get("attempt") for rec in records if type(rec.get("attempt")) is int) != list(range(1, attempts + 1)):
            return False
        for rec in records:
            r_rc = rec.get("rc")
            if type(r_rc) is not int or r_rc == 0:
                return False
            if (rec.get("remote_job_id") not in (None, "") or rec.get("job") not in (None, "")
                    or rec.get("resumed") is True):
                return False
            r_rem_att = rec.get("remote_attempt")
            if r_rem_att not in (None, "") and r_rem_att != f"{tid}-a{rec.get('attempt')}":
                return False
            if rec.get("cost_source") not in (None, "", "queue_wall_clock"):
                return False
            if "wall_s" in rec and rec.get("wall_s") is not None:
                ws_f = _safe_finite_float(rec.get("wall_s"))
                if ws_f is None or ws_f < 0.0:
                    return False
        history = row.get("history")
        if not isinstance(history, list) or not history or not all(isinstance(ev, dict) for ev in history):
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
        for idx, ev in enumerate(history):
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
                bf_f = _safe_finite_float(ev.get("actual_gpuh"))
                src = ev.get("source")
                src_low = src.strip().lower() if isinstance(src, str) else ""
                if (ev.get("by") != "monitor"
                        or bf_f is None or bf_f != 0.0
                        or not src_low
                        or "remote_executed" in src_low
                        or not pre_staging_source_re.fullmatch(src_low)):
                    return False
                has_monitor_zero_backfill = True
                last_backfill_idx = idx
        return (
            dispatch_count == attempts
            and exit_count == attempts
            and open_dispatches == 0
            and has_monitor_zero_backfill
            and last_backfill_idx > last_exec_idx
        )

    def _settled_row_meets_duration_floor(
        self,
        row,
        request_id,
        *,
        expected_sha,
        wall_s,
        settled_gpuh,
        require_positive_floor=False,
        cpu_rep=None,
        tp_cpu=None,
        proof_cpu=None,
        tp_cpu_source=None,
        require_cpu=False,
    ):
        """Ensure settled_gpuh (and optional settled CPU seconds) satisfy current harvest/remote + prior attempt_records floor."""
        rem_s = 0.0
        if (expected_sha and str(row.get("node") or "") in ("colab-g1", "boden-4090d")
                and hasattr(self.host, "_read_g1_remote_duration")):
            try:
                _, r_dur = self.host._read_g1_remote_duration(
                    self.repository, str(row.get("id") or ""), request_id, expected_sha
                )
                r_dur_f = _safe_finite_float(r_dur)
                if r_dur_f is not None and r_dur_f > 0.0:
                    rem_s = r_dur_f
            except (OSError, ValueError):
                rem_s = 0.0
        try:
            pos_walls, _pr_walls, nr_prior = _extract_attempt_wall_bounds(
                row, exc_cls=ValueError, label=str(row.get("id") or request_id), strict_record_dicts=True
            )
        except ValueError:
            return False
        ver_s = max(float(wall_s or 0.0), rem_s)
        min_billed_s = (ver_s + sum(nr_prior)) if ver_s > 0.0 else sum(pos_walls)
        if require_positive_floor and min_billed_s <= 0.0:
            return False
        if min_billed_s > 0.0 and settled_gpuh + 1e-6 < max(1e-6, round(min_billed_s / 3600.0, 6)):
            return False
        if require_cpu and min_billed_s > 0.0:
            csrc = str(tp_cpu_source or "").strip().lower()
            if csrc not in {"reported", "wall_clock_fallback"}:
                return False
            if csrc == "reported" and cpu_rep is None:
                return False
            min_cpu_s = cpu_rep if (csrc == "reported" and cpu_rep is not None) else max(cpu_rep or 0.0, min_billed_s)
            if tp_cpu is None or tp_cpu + 1e-3 < min_cpu_s:
                return False
            if proof_cpu is None or proof_cpu + 1e-3 < min_cpu_s:
                return False
        return True

    def _row_is_verified_reconciled_harvest(self, row, request_id):
        """Allow reopening past a terminal done/failed GPU queue row ONLY after host harvest-reconcile proved positive finite actual cost."""
        import math
        if row.get("status") not in {"done", "failed"} or row.get("reconcile_needed") is True:
            return False
        cg_rh = row.get("codex_general")
        if cg_rh is not None and not isinstance(cg_rh, dict):
            return False
        av_rh = str(row.get("argv_task") or "").strip()
        cg_req = str(cg_rh.get("request") or "").strip() if isinstance(cg_rh, dict) else ""
        if (av_rh and cg_req and av_rh != cg_req) or (cg_req and cg_req != request_id):
            return False
        argv = row.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(token, str) for token in argv):
            return False
        options = [part.split("=", 1)[0] for part in argv]
        if any(options.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
            return False
        queue = load_queue(self.state_path.parent, self.repository, require_deployed=False)
        pending = reservation_path(queue, argv)
        if pending is None or os.path.lexists(pending):
            return False
        bstate = self.state()
        by_rk_map = bstate.get("by_request_key") or {}
        if not queue_row_belongs_to(row, request_id, known_requests=by_rk_map):
            return False
        if av_rh != request_id and cg_req != request_id and _note_is_ambiguous_for_request(row.get("note"), request_id, by_rk_map):
            return False
        rk_row = by_rk_map.get(request_id)
        if not isinstance(rk_row, dict) or rk_row.get("status") != "done":
            return False
        mid = rk_row.get("primary_mail")
        job_row = (bstate.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
        if not isinstance(job_row, dict) or job_row.get("status") != "done":
            return False
        actual_f = _safe_finite_float(rk_row.get("actual_gpuh"))
        job_ag_f = _safe_finite_float(job_row.get("actual_gpuh"))
        if actual_f is None or actual_f <= 0 or job_ag_f is None or abs(job_ag_f - actual_f) > 1e-6:
            return False
        if rk_row.get("reconciled_science_harvest") is not None or job_row.get("reconciled_science_harvest") is not None:
            return False
        rh = rk_row.get("reconciled_harvest")
        if not isinstance(rh, dict) or job_row.get("reconciled_harvest") != rh:
            return False
        if (rh.get("request") != request_id
                or rh.get("mode") != "infrastructure"
                or rh.get("harvest_status") not in HARVEST_INFRA_STATUSES):
            return False
        rh_ag_f = _safe_finite_float(rh.get("actual_gpuh"))
        rh_cpu_agg = _safe_finite_float(rh.get("cpu_seconds"))
        all_tasks_rh = rh.get("tasks")
        all_tids_rh = rh.get("task_ids")
        if (rh_ag_f is None or abs(rh_ag_f - actual_f) > 1e-6 or rh_cpu_agg is None or rh_cpu_agg < 0
                or not isinstance(all_tasks_rh, list) or not all_tasks_rh
                or not all(isinstance(x, dict) for x in all_tasks_rh)
                or not isinstance(all_tids_rh, list)
                or [str(x.get("task_id") or "") for x in all_tasks_rh] != [str(x) for x in all_tids_rh]):
            return False
        sum_rh_ag = 0.0
        sum_rh_cpu = 0.0
        for x_tp in all_tasks_rh:
            x_ag = _safe_finite_float(x_tp.get("actual_gpuh"))
            x_cp = _safe_finite_float(x_tp.get("cpu_seconds"))
            x_cs = str(x_tp.get("cpu_seconds_source") or "").strip().lower()
            x_hs = str(x_tp.get("harvest_status") or "").strip().lower()
            if (x_ag is None or x_ag <= 0 or x_cp is None or x_cp < 0
                    or x_cs not in {"reported", "wall_clock_fallback"}
                    or x_hs not in HARVEST_INFRA_STATUSES):
                return False
            sum_rh_ag += x_ag
            sum_rh_cpu += x_cp
        if actual_f + 1e-6 < round(sum_rh_ag, 6) or rh_cpu_agg + 1e-3 < round(sum_rh_cpu, 6):
            return False
        tid = str(row.get("id") or "")
        if not tid or tid not in (rh.get("task_ids") or []):
            return False
        proof_tasks = [tp for tp in (rh.get("tasks") or []) if isinstance(tp, dict) and tp.get("task_id") == tid]
        if len(proof_tasks) != 1:
            return False
        tp_rh = proof_tasks[0]
        sha_map_rh = rh.get("harvest_sha256_by_task")
        if not isinstance(sha_map_rh, dict) or tid not in sha_map_rh:
            return False
        tp_hsha = str(tp_rh.get("harvest_sha256") or "").strip().lower()
        map_sha_rh = str(sha_map_rh.get(tid) or "").strip().lower()
        if map_sha_rh != tp_hsha:
            return False
        top_sha_rh = str(rh.get("harvest_sha256") or "").strip().lower()
        if len(rh.get("tasks") or []) == 1:
            if top_sha_rh != tp_hsha:
                return False
        elif top_sha_rh != "":
            return False
        expected_sha = tp_hsha
        row_sha = str(row.get("result_sha256") or "").strip().lower()
        repo_res_rh = self.repository.resolve()
        if not hasattr(self.host, "_resolve_task_local_json"):
            return False
        output_rh = self.host._resolve_task_local_json(argv, repo_res_rh)
        wall_s_rh = 0.0
        cpu_rep_rh = None
        if row.get("status") == "done" or row_sha or expected_sha or tp_hsha:
            if not expected_sha or row_sha != expected_sha or tp_hsha != expected_sha:
                return False
            if row.get("status") == "failed" and row.get("harvest_reconciled") is not True:
                return False
            if (output_rh is None or not output_rh.is_file() or output_rh.resolve() != output_rh
                    or not output_rh.resolve().is_relative_to(repo_res_rh)):
                return False
            hp_rh = tp_rh.get("harvest_path")
            if not isinstance(hp_rh, str) or not hp_rh.strip():
                return False
            fp_rh = Path(hp_rh) if Path(hp_rh).is_absolute() else (repo_res_rh / hp_rh)
            if fp_rh.resolve() != fp_rh or not fp_rh.resolve().is_relative_to(repo_res_rh) or output_rh != fp_rh:
                return False
            try:
                raw_rh = output_rh.read_bytes()
                if digest(raw_rh) != expected_sha:
                    return False
                obj_rh = read_object(raw_rh)
                wall_s_rh = _extract_harvest_wall_seconds(obj_rh, strict=True, exc_cls=ValueError, label=tid)
                cpu_rep_rh = _validate_harvest_cpu_seconds(obj_rh, strict=True, exc_cls=ValueError, label=tid)
            except (OSError, ValueError):
                return False
            if not isinstance(obj_rh, dict) or obj_rh.get("completed") is True:
                return False
            if not hasattr(self.host, "_has_nonempty_science_payload") or self.host._has_nonempty_science_payload(obj_rh):
                return False
            if not hasattr(self.host, "_find_partial_science_keys"):
                return False
            tp_s_rh = str(tp_rh.get("harvest_status") or "").strip().lower()
            if tp_s_rh not in HARVEST_INFRA_STATUSES:
                return False
            pkeys_rh = self.host._find_partial_science_keys(obj_rh)
            obj_stat_rh = str(obj_rh.get("status") or "").strip().lower()
            if obj_stat_rh:
                if obj_stat_rh != tp_s_rh:
                    return False
            else:
                early_stages = getattr(self.host, "HARVEST_INFRA_EARLY_STAGES", None)
                early_env_keys = getattr(self.host, "HARVEST_EARLY_ERROR_ENVELOPE_KEYS", None)
                is_empty_skel = getattr(self.host, "_is_empty_skeleton_value", None)
                is_valid_early = getattr(self.host, "_is_valid_early_error_envelope", None)
                if not (early_stages and early_env_keys and callable(is_empty_skel) and callable(is_valid_early)):
                    return False
                stage_rh = str(obj_rh.get("stage") or "").strip().lower()
                err_rh = obj_rh.get("error")
                unk_rh = [
                    k for k, v in obj_rh.items()
                    if str(k) not in early_env_keys and not is_empty_skel(v)
                ]
                if not (tp_s_rh == "infrastructure"
                        and tp_rh.get("harvest_status_source") == "early_stage_error"
                        and stage_rh in early_stages
                        and isinstance(err_rh, str) and bool(err_rh.strip())
                        and not bool(obj_rh.get("completed"))
                        and not pkeys_rh
                        and is_valid_early(obj_rh)
                        and not unk_rh):
                    return False
            if pkeys_rh:
                if (tp_rh.get("contains_partial_artifacts") is not True
                        or rh.get("contains_partial_artifacts") is not True
                        or not (hasattr(self.host, "_has_verified_crash_evidence")
                                and self.host._has_verified_crash_evidence(obj_rh, tp_s_rh))):
                    return False
        else:
            if row.get("harvest_reconciled") is not True:
                return False
            if output_rh is None or os.path.lexists(output_rh):
                return False
            hp_rh = tp_rh.get("harvest_path")
            if not isinstance(hp_rh, str) or not hp_rh.strip():
                return False
            fp_rh = Path(hp_rh) if Path(hp_rh).is_absolute() else (repo_res_rh / hp_rh)
            out_res_rh = output_rh.resolve(strict=False)
            fp_res_rh = fp_rh.resolve(strict=False)
            if (output_rh != fp_rh
                    or out_res_rh != output_rh or fp_res_rh != fp_rh
                    or not fp_res_rh.is_relative_to(repo_res_rh) or fp_res_rh == repo_res_rh):
                return False
        row_ag_f = _safe_finite_float(row.get("actual_gpuh"))
        if row_ag_f is None or row_ag_f <= 0.0:
            return False
        tp_ag_f = _safe_finite_float(tp_rh.get("actual_gpuh"))
        if tp_ag_f is None or abs(row_ag_f - tp_ag_f) > 1e-6:
            return False
        tp_cpu_rh = _safe_finite_float(tp_rh.get("cpu_seconds"))
        rh_cpu_rh = _safe_finite_float(rh.get("cpu_seconds"))
        if not self._settled_row_meets_duration_floor(
            row,
            request_id,
            expected_sha=expected_sha,
            wall_s=wall_s_rh,
            settled_gpuh=row_ag_f,
            require_positive_floor=True,
            cpu_rep=cpu_rep_rh,
            tp_cpu=tp_cpu_rh,
            proof_cpu=rh_cpu_rh,
            tp_cpu_source=tp_rh.get("cpu_seconds_source"),
            require_cpu=True,
        ):
            return False
        return True

    def _row_is_verified_science_harvest(self, row, request_id):
        """Allow host-verified scientific harvest collection ONLY on a clean terminal done/rc=0 queue row."""
        if row.get("status") != "done" or row.get("reconcile_needed") is True:
            return False
        if row.get("science_harvest_reconciled") is not True:
            return False
        recs = row.get("attempt_records")
        row_att = row.get("attempts")
        if (not isinstance(recs, list) or not recs or not isinstance(recs[-1], dict)
                or type(recs[-1].get("rc")) is not int or recs[-1].get("rc") != 0
                or type(row_att) is not int or row_att <= 0
                or type(recs[-1].get("attempt")) is not int or recs[-1].get("attempt") != row_att):
            return False
        cg = row.get("codex_general")
        if cg is not None and not isinstance(cg, dict):
            return False
        av_sh = str(row.get("argv_task") or "").strip()
        cg_req = str(cg.get("request") or "").strip() if isinstance(cg, dict) else ""
        if (av_sh and cg_req and av_sh != cg_req) or (cg_req and cg_req != request_id):
            return False
        argv = row.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(token, str) for token in argv):
            return False
        options = [part.split("=", 1)[0] for part in argv]
        if any(options.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
            return False
        queue = load_queue(self.state_path.parent, self.repository, require_deployed=False)
        pending = reservation_path(queue, argv)
        if pending is None or os.path.lexists(pending):
            return False
        bstate = self.state()
        by_rk_map = bstate.get("by_request_key") or {}
        if not queue_row_belongs_to(row, request_id, known_requests=by_rk_map):
            return False
        if av_sh != request_id and cg_req != request_id and _note_is_ambiguous_for_request(row.get("note"), request_id, by_rk_map):
            return False
        rk_row = by_rk_map.get(request_id)
        if not isinstance(rk_row, dict) or rk_row.get("status") != "done":
            return False
        mid = rk_row.get("primary_mail")
        job_row = (bstate.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
        if not isinstance(job_row, dict) or job_row.get("status") != "done":
            return False
        if isinstance(cg, dict) and cg.get("attempt"):
            if cg.get("attempt") != rk_row.get("attempt_id") or cg.get("attempt") != job_row.get("attempt_id"):
                return False
        actual_f = _safe_finite_float(rk_row.get("actual_gpuh"))
        job_ag_f = _safe_finite_float(job_row.get("actual_gpuh"))
        if actual_f is None or actual_f <= 0 or job_ag_f is None or abs(job_ag_f - actual_f) > 1e-6:
            return False
        if rk_row.get("reconciled_harvest") is not None or job_row.get("reconciled_harvest") is not None:
            return False
        rsh = rk_row.get("reconciled_science_harvest")
        if (not isinstance(rsh, dict) or job_row.get("reconciled_science_harvest") != rsh
                or rsh.get("request") != request_id or rsh.get("mode") != "science"):
            return False
        rsh_ag_f = _safe_finite_float(rsh.get("actual_gpuh"))
        rsh_cpu_agg = _safe_finite_float(rsh.get("cpu_seconds"))
        all_tasks_rsh = rsh.get("tasks")
        all_tids_rsh = rsh.get("task_ids")
        if (rsh_ag_f is None or abs(rsh_ag_f - actual_f) > 1e-6 or rsh_cpu_agg is None or rsh_cpu_agg < 0
                or not isinstance(all_tasks_rsh, list) or not all_tasks_rsh
                or not all(isinstance(x, dict) for x in all_tasks_rsh)
                or not isinstance(all_tids_rsh, list)
                or [str(x.get("task_id") or "") for x in all_tasks_rsh] != [str(x) for x in all_tids_rsh]):
            return False
        sum_rsh_ag = 0.0
        sum_rsh_cpu = 0.0
        for x_tp in all_tasks_rsh:
            x_ag = _safe_finite_float(x_tp.get("actual_gpuh"))
            x_cp = _safe_finite_float(x_tp.get("cpu_seconds"))
            x_cs = str(x_tp.get("cpu_seconds_source") or "").strip().lower()
            if x_ag is None or x_ag <= 0 or x_cp is None or x_cp < 0 or x_cs not in {"reported", "wall_clock_fallback"}:
                return False
            sum_rsh_ag += x_ag
            sum_rsh_cpu += x_cp
        if actual_f + 1e-6 < round(sum_rsh_ag, 6) or rsh_cpu_agg + 1e-3 < round(sum_rsh_cpu, 6):
            return False
        tid = str(row.get("id") or "")
        if not tid or tid not in (rsh.get("task_ids") or []):
            return False
        proof_tasks = [tp for tp in (rsh.get("tasks") or []) if isinstance(tp, dict) and tp.get("task_id") == tid]
        if len(proof_tasks) != 1:
            return False
        pt = proof_tasks[0]
        sha_map_sh = rsh.get("harvest_sha256_by_task")
        if not isinstance(sha_map_sh, dict) or tid not in sha_map_sh:
            return False
        pt_sha = str(pt.get("harvest_sha256") or "").strip().lower()
        map_sha_sh = str(sha_map_sh.get(tid) or "").strip().lower()
        if not pt_sha or map_sha_sh != pt_sha:
            return False
        top_sha_sh = str(rsh.get("harvest_sha256") or "").strip().lower()
        if len(rsh.get("tasks") or []) == 1:
            if top_sha_sh != pt_sha:
                return False
        elif top_sha_sh != "":
            return False
        expected_sha = pt_sha
        if str(row.get("result_sha256") or "").strip().lower() != expected_sha:
            return False
        row_ag_f = _safe_finite_float(row.get("actual_gpuh"))
        if row_ag_f is None or row_ag_f <= 0.0:
            return False
        pt_stat = str(pt.get("harvest_status") or "").strip().lower()
        if not hasattr(self.host, "_resolve_task_local_json"):
            return False
        repo_res_sh = self.repository.resolve()
        output = self.host._resolve_task_local_json(argv, repo_res_sh)
        if (output is None or not output.is_file() or output.resolve() != output
                or not output.resolve().is_relative_to(repo_res_sh)):
            return False
        hp_sh = pt.get("harvest_path")
        if not isinstance(hp_sh, str) or not hp_sh.strip():
            return False
        fp_sh = Path(hp_sh) if Path(hp_sh).is_absolute() else (repo_res_sh / hp_sh)
        if fp_sh.resolve() != fp_sh or not fp_sh.resolve().is_relative_to(repo_res_sh) or output != fp_sh:
            return False
        try:
            raw_art = output.read_bytes()
        except OSError:
            return False
        if digest(raw_art) != str(expected_sha).lower():
            return False
        try:
            art_obj = read_object(raw_art)
            wall_s_sh = _extract_harvest_wall_seconds(art_obj, strict=True, exc_cls=ValueError, label=tid)
            cpu_rep_sh = _validate_harvest_cpu_seconds(art_obj, strict=True, exc_cls=ValueError, label=tid)
        except ValueError:
            return False
        if (not isinstance(art_obj, dict)
                or str(art_obj.get("status") or "").strip().lower() != pt_stat
                or ("completed" in art_obj and art_obj["completed"] is not None and art_obj["completed"] is not True)):
            return False
        if hasattr(self.host, "_find_science_failure_field") and self.host._find_science_failure_field(art_obj) is not None:
            return False
        pt_custom_verified = False
        if not is_valid_science_harvest_status(pt_stat):
            if pt.get("harvest_status_source") != "science_payload_status":
                return False
            if not hasattr(self.host, "_has_substantive_science_payload"):
                return False
            art_has_sci = self.host._has_substantive_science_payload(art_obj)
            if not is_valid_science_harvest_status(pt_stat, has_science_payload=art_has_sci):
                return False
            pt_custom_verified = True
        rsh_stat = str(rsh.get("harvest_status") or "").strip().lower()
        if not is_valid_science_harvest_status(rsh_stat):
            if not (pt_custom_verified and rsh_stat == pt_stat):
                return False
        tp_ag_f = _safe_finite_float(pt.get("actual_gpuh"))
        if tp_ag_f is None or abs(row_ag_f - tp_ag_f) > 1e-6:
            return False
        tp_cpu_sh = _safe_finite_float(pt.get("cpu_seconds"))
        rsh_cpu_sh = _safe_finite_float(rsh.get("cpu_seconds"))
        if not self._settled_row_meets_duration_floor(
            row,
            request_id,
            expected_sha=str(expected_sha).lower(),
            wall_s=wall_s_sh,
            settled_gpuh=row_ag_f,
            require_positive_floor=True,
            cpu_rep=cpu_rep_sh,
            tp_cpu=tp_cpu_sh,
            proof_cpu=rsh_cpu_sh,
            tp_cpu_source=pt.get("cpu_seconds_source"),
            require_cpu=True,
        ):
            return False
        return True

    def ensure_gpu_available(
        self,
        topic,
        request_id,
        *,
        required=True,
        allow_verified_zero_cost_cancelled=False,
        allow_verified_reconciled_harvest=False,
        allow_verified_science_harvest=False,
        accounted_gpu_hours=None,
        tasks_snapshot=None,
        known_requests=None,
    ):
        path = self.state_path.parent / "gpu_tasks.json"
        accounted_f = _safe_finite_float(accounted_gpu_hours)
        accounted_ok = accounted_f is not None and accounted_f > 0.0
        if tasks_snapshot is False:
            if required or allow_verified_reconciled_harvest or allow_verified_science_harvest or accounted_ok:
                raise ValueError("original GPU queue state is missing; cannot authorize a GPU start or reconcile harvest")
            return
        if tasks_snapshot is None:
            if not path.exists():
                if required or allow_verified_reconciled_harvest or allow_verified_science_harvest or accounted_ok:
                    raise ValueError("original GPU queue state is missing; cannot authorize a GPU start or reconcile harvest")
                return
            tasks = read_object(path.read_bytes()).get("tasks")
        else:
            tasks = tasks_snapshot
        if not isinstance(tasks, list) or not all(isinstance(row, dict) for row in tasks):
            raise ValueError("original GPU queue state is unavailable for reconciliation")
        if known_requests is None:
            bstate_kn = self.state()
            by_rk_kn = bstate_kn.get("by_request_key") if isinstance(bstate_kn, dict) else None
            known_rks = set(by_rk_kn) if isinstance(by_rk_kn, dict) else set()
        else:
            known_rks = set(known_requests)
        tid_counts: dict[str, int] = {}
        for _tr in tasks:
            _tid_k = str(_tr.get("id") or "").strip()
            if _tid_k:
                tid_counts[_tid_k] = tid_counts.get(_tid_k, 0) + 1
        verified_rh_ids: set[str] = set()
        verified_rh_gpuh = 0.0
        verified_sh_ids: set[str] = set()
        verified_sh_gpuh = 0.0
        verified_acc_rh_ids: set[str] = set()
        verified_acc_rh_gpuh = 0.0
        verified_acc_sh_ids: set[str] = set()
        verified_acc_sh_gpuh = 0.0
        matched_accounted_gpuh = 0.0
        matched_unsettled_min_gpuh = 0.0
        saw_unsettled_accounted = False
        for row in tasks:
            same_request = queue_row_belongs_to(row, request_id, known_requests=known_rks)
            same_topic_active = row.get("topic") == topic and row.get("status") in {
                "pending", "queued", "running", "allocating"}
            same_topic_reconcile = row.get("topic") == topic and row.get("reconcile_needed") is True
            if same_topic_active or same_topic_reconcile:
                raise ValueError("original GPU queue already records active or unreconciled topic work")
            if same_request:
                _row_tid_c = str(row.get("id") or "").strip()
                if _row_tid_c and tid_counts.get(_row_tid_c, 0) > 1:
                    raise ValueError(
                        f"duplicate GPU queue task_id {_row_tid_c} in gpu_tasks.json for {request_id}"
                    )
                if allow_verified_zero_cost_cancelled and (
                        self._row_is_verified_zero_cost_cancelled(row, request_id)
                        or self._row_is_verified_zero_cost_pre_staging_failed(row, request_id)):
                    continue
                if allow_verified_reconciled_harvest and self._row_is_verified_reconciled_harvest(row, request_id):
                    verified_rh_ids.add(str(row.get("id") or ""))
                    verified_rh_gpuh += float(row.get("actual_gpuh") or 0.0)
                    continue
                if allow_verified_science_harvest and self._row_is_verified_science_harvest(row, request_id):
                    verified_sh_ids.add(str(row.get("id") or ""))
                    verified_sh_gpuh += float(row.get("actual_gpuh") or 0.0)
                    continue
                if (accounted_ok
                        and row.get("status") in {"done", "failed", "cancelled"}
                        and row.get("reconcile_needed") is not True):
                    if (self._row_is_verified_zero_cost_cancelled(row, request_id)
                            or self._row_is_verified_zero_cost_pre_staging_failed(row, request_id)):
                        continue
                    rk_row_acc = (self.state().get("by_request_key") or {}).get(request_id)
                    has_br_rh = isinstance(rk_row_acc, dict) and isinstance(rk_row_acc.get("reconciled_harvest"), dict)
                    has_br_rsh = isinstance(rk_row_acc, dict) and isinstance(rk_row_acc.get("reconciled_science_harvest"), dict)
                    if has_br_rh or row.get("harvest_reconciled") is True:
                        if not self._row_is_verified_reconciled_harvest(row, request_id):
                            raise ValueError(
                                f"terminal GPU queue row {row.get('id')} for {request_id} failed reconciled harvest verification"
                            )
                        verified_acc_rh_ids.add(str(row.get("id") or ""))
                        verified_acc_rh_gpuh += float(row.get("actual_gpuh") or 0.0)
                    if has_br_rsh or row.get("science_harvest_reconciled") is True:
                        if not self._row_is_verified_science_harvest(row, request_id):
                            raise ValueError(
                                f"terminal GPU queue row {row.get('id')} for {request_id} failed science harvest verification"
                            )
                        verified_acc_sh_ids.add(str(row.get("id") or ""))
                        verified_acc_sh_gpuh += float(row.get("actual_gpuh") or 0.0)
                    argv = row.get("argv")
                    if argv is not None:
                        if not isinstance(argv, list) or not argv or not all(isinstance(tok, str) for tok in argv):
                            raise ValueError(f"terminal GPU queue row {row.get('id')} for {request_id} has invalid argv")
                        opts = [part.split("=", 1)[0] for part in argv]
                        if any(opts.count(flag) > 1 for flag in ("--dir", "--local-json", "--remote-json")):
                            raise ValueError(f"terminal GPU queue row {row.get('id')} for {request_id} has duplicate output flags")
                        queue = load_queue(self.state_path.parent, self.repository, require_deployed=False)
                        pending = reservation_path(queue, argv)
                        if pending is None or os.path.lexists(pending):
                            raise ValueError(f"terminal GPU queue row {row.get('id')} for {request_id} still has active reservation")
                    raw_ag = row.get("actual_gpuh")
                    exp_sha = str(row.get("result_sha256") or "").lower()
                    if raw_ag is not None:
                        ag_f = _safe_finite_float(raw_ag)
                        if ag_f is None or ag_f < 0.0:
                            raise ValueError(
                                f"terminal GPU queue row {row.get('id')} for {request_id} lacks finite actual_gpuh"
                            )
                        if ag_f == 0.0:
                            raise ValueError(
                                f"terminal GPU queue row {row.get('id')} for {request_id} claims actual_gpuh=0.0 "
                                "without verified zero-cost proof"
                            )
                        row_settled_min = ag_f
                        s_ver_s = 0.0
                        if exp_sha:
                            if argv is None or not hasattr(self.host, "_resolve_task_local_json"):
                                raise ValueError(
                                    f"terminal GPU queue row {row.get('id')} cannot verify SHA-bound harvest path"
                                )
                            try:
                                lj = self.host._resolve_task_local_json(argv, self.repository)
                            except (OSError, ValueError):
                                lj = None
                            if lj is None or not os.path.lexists(lj):
                                raise ValueError(
                                    f"terminal GPU queue row {row.get('id')} missing SHA-bound harvest file"
                                )
                            if not lj.is_file() or lj.resolve() != lj or not lj.resolve().is_relative_to(self.repository.resolve()):
                                raise ValueError(
                                    f"terminal GPU queue row {row.get('id')} has redirected/invalid harvest path"
                                )
                            raw_lj = lj.read_bytes()
                            if digest(raw_lj) != exp_sha:
                                raise ValueError(
                                    f"terminal GPU queue row {row.get('id')} harvest sha256 mismatch"
                                )
                            try:
                                hobj = read_object(raw_lj)
                            except ValueError as exc:
                                raise ValueError(
                                    f"terminal GPU queue row {row.get('id')} unreadable SHA-bound harvest JSON: {exc}"
                                ) from None
                            s_wall_s = _extract_harvest_wall_seconds(
                                hobj,
                                strict=True,
                                exc_cls=ValueError,
                                label=f"terminal GPU queue row {row.get('id')}",
                            )
                            _validate_harvest_cpu_seconds(
                                hobj,
                                strict=True,
                                exc_cls=ValueError,
                                label=f"terminal GPU queue row {row.get('id')}",
                            )
                            s_rem_s = 0.0
                            if (str(row.get("node") or "") in ("colab-g1", "boden-4090d")
                                    and hasattr(self.host, "_read_g1_remote_duration")):
                                try:
                                    _, r_dur = self.host._read_g1_remote_duration(
                                        self.repository, str(row.get("id") or ""), request_id, exp_sha
                                    )
                                    r_dur_f = _safe_finite_float(r_dur)
                                    if r_dur_f is not None and r_dur_f > 0.0:
                                        s_rem_s = r_dur_f
                                except (OSError, ValueError):
                                    s_rem_s = 0.0
                            s_ver_s = max(s_wall_s, s_rem_s)
                        pos_walls_ag, _pr_walls_ag, non_resumed_prior_ag = _extract_attempt_wall_bounds(
                            row, exc_cls=ValueError, label=f"terminal GPU queue row {row.get('id')}", strict_record_dicts=True
                        )
                        if s_ver_s > 0.0:
                            row_settled_min = max(row_settled_min, (s_ver_s + sum(non_resumed_prior_ag)) / 3600.0)
                        elif pos_walls_ag and not self._row_is_verified_reconciled_harvest(row, request_id):
                            row_settled_min = max(row_settled_min, sum(pos_walls_ag) / 3600.0)
                        matched_accounted_gpuh += row_settled_min
                        continue
                    # Normal gpu_queue.py rc=0 completion leaves actual_gpuh=None on gpu_tasks.json while recording
                    # settled actual_gpuh in gpt_bridge_state.json; cross-check against Bridge + verified wall_seconds.
                    if argv is None:
                        raise ValueError(
                            f"unsettled terminal GPU queue row {row.get('id')} for {request_id} missing argv for reservation/cost check"
                        )
                    saw_unsettled_accounted = True
                    harvest_wall_s = 0.0
                    if exp_sha:
                        if not hasattr(self.host, "_resolve_task_local_json"):
                            raise ValueError(
                                f"unsettled terminal GPU queue row {row.get('id')} cannot verify SHA-bound harvest path"
                            )
                        try:
                            lj = self.host._resolve_task_local_json(argv, self.repository)
                        except (OSError, ValueError):
                            lj = None
                        if lj is None or not os.path.lexists(lj):
                            raise ValueError(
                                f"unsettled terminal GPU queue row {row.get('id')} missing SHA-bound harvest file"
                            )
                        if not lj.is_file() or lj.resolve() != lj or not lj.resolve().is_relative_to(self.repository.resolve()):
                            raise ValueError(
                                f"unsettled terminal GPU queue row {row.get('id')} has redirected/invalid harvest path"
                            )
                        raw_lj = lj.read_bytes()
                        if digest(raw_lj) != exp_sha:
                            raise ValueError(
                                f"unsettled terminal GPU queue row {row.get('id')} harvest sha256 mismatch"
                            )
                        try:
                            hobj = read_object(raw_lj)
                        except ValueError as exc:
                            raise ValueError(
                                f"unsettled terminal GPU queue row {row.get('id')} unreadable SHA-bound harvest JSON: {exc}"
                            ) from None
                        harvest_wall_s = _extract_harvest_wall_seconds(
                            hobj,
                            strict=True,
                            exc_cls=ValueError,
                            label=f"unsettled terminal GPU queue row {row.get('id')}",
                        )
                        _validate_harvest_cpu_seconds(
                            hobj,
                            strict=True,
                            exc_cls=ValueError,
                            label=f"unsettled terminal GPU queue row {row.get('id')}",
                        )
                    remote_dur_s = 0.0
                    if (exp_sha and str(row.get("node") or "") in ("colab-g1", "boden-4090d")
                            and hasattr(self.host, "_read_g1_remote_duration")):
                        try:
                            _, r_dur = self.host._read_g1_remote_duration(
                                self.repository, str(row.get("id") or ""), request_id, exp_sha
                            )
                            r_dur_f = _safe_finite_float(r_dur)
                            if r_dur_f is not None and r_dur_f > 0.0:
                                remote_dur_s = r_dur_f
                        except (OSError, ValueError):
                            remote_dur_s = 0.0
                    verified_exec_s = max(harvest_wall_s, remote_dur_s)
                    raw_hist = row.get("history")
                    if raw_hist is not None and not isinstance(raw_hist, list):
                        raise ValueError(f"terminal GPU queue row {row.get('id')} has malformed history")
                    has_unbound_retry = any(
                        (not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False)
                        for ev in (raw_hist or [])
                    )
                    recs = row.get("attempt_records") or []
                    if not isinstance(recs, list):
                        raise ValueError(f"terminal GPU queue row {row.get('id')} has malformed attempt_records")
                    raw_att = row.get("attempts")
                    cur_att = raw_att if type(raw_att) is int and raw_att > 0 else None
                    positive_rec_walls = []
                    prior_walls = []
                    non_resumed_prior_walls = []
                    non_resumed_all_walls = []
                    for r_idx, r in enumerate(recs):
                        if not isinstance(r, dict):
                            raise ValueError(f"terminal GPU queue row {row.get('id')} has malformed attempt_record")
                        rw_f = _safe_finite_float(r.get("wall_s"))
                        if rw_f is None or rw_f <= 0.0:
                            continue
                        positive_rec_walls.append(rw_f)
                        is_resumed_bound = (r.get("resumed") is True and not has_unbound_retry)
                        if not is_resumed_bound:
                            non_resumed_all_walls.append(rw_f)
                        r_att = r.get("attempt")
                        is_final = (
                            r_idx == len(recs) - 1
                            and cur_att is not None
                            and type(r_att) is int
                            and r_att == cur_att
                        )
                        if not is_final:
                            prior_walls.append(rw_f)
                            if not is_resumed_bound:
                                non_resumed_prior_walls.append(rw_f)
                    if verified_exec_s > 0.0:
                        row_min_s = verified_exec_s + sum(non_resumed_prior_walls)
                        if row.get("status") in {"failed", "cancelled"} and not exp_sha and positive_rec_walls:
                            row_min_s = max(row_min_s, sum(positive_rec_walls))
                    elif positive_rec_walls:
                        row_min_s = sum(positive_rec_walls)
                    else:
                        row_min_s = 0.0
                    if row_min_s > 0.0:
                        matched_unsettled_min_gpuh += row_min_s / 3600.0
                    continue
                raise ValueError("original GPU queue already records this request or active topic work")
        if accounted_ok and matched_accounted_gpuh > accounted_f + 1e-4 + 1e-9:
            raise ValueError(
                f"GPU queue terminal cost ({matched_accounted_gpuh:.6f} GPUh) exceeds accounted slot cost "
                f"({accounted_f:.6f} GPUh) for {request_id}"
            )
        if accounted_ok and saw_unsettled_accounted:
            bstate = self.state()
            rk_row = (bstate.get("by_request_key") or {}).get(request_id)
            if not isinstance(rk_row, dict) or rk_row.get("status") != "done":
                raise ValueError(
                    f"normal terminal GPU queue row for {request_id} requires completed Bridge record"
                )
            br_ag_f = _safe_finite_float(rk_row.get("actual_gpuh"))
            if br_ag_f is None or br_ag_f < 0.0 or abs(br_ag_f - accounted_f) > 1e-4 + 1e-9:
                raise ValueError(
                    f"Bridge settled actual_gpuh ({rk_row.get('actual_gpuh')!r}) does not match accounted slot cost "
                    f"({accounted_f:.6f} GPUh) for {request_id}"
                )
            total_min = matched_accounted_gpuh + matched_unsettled_min_gpuh
            tol_gpuh = max(0.005, 0.02 * total_min)
            if total_min > 0.0 and accounted_f + tol_gpuh < total_min:
                raise ValueError(
                    f"accounted slot cost ({accounted_f:.6f} GPUh) under-reports verified GPU execution minimum "
                    f"({total_min:.6f} GPUh) for {request_id}"
                )
        if accounted_ok and not allow_verified_reconciled_harvest:
            bstate_acc_rh = self.state()
            rk_row_acc_rh = (bstate_acc_rh.get("by_request_key") or {}).get(request_id) or {}
            rh_acc = rk_row_acc_rh.get("reconciled_harvest")
            if isinstance(rh_acc, dict):
                expected_acc_ids = [str(tid) for tid in (rh_acc.get("task_ids") or []) if str(tid)]
                if not expected_acc_ids or set(expected_acc_ids) != verified_acc_rh_ids:
                    raise ValueError(
                        f"accounted reconciled harvest task set incomplete or missing in gpu_tasks.json for {request_id}: "
                        f"expected={sorted(set(expected_acc_ids))}, verified={sorted(verified_acc_rh_ids)}"
                    )
                br_acc_f = _safe_finite_float(rk_row_acc_rh.get("actual_gpuh"))
                if br_acc_f is None or abs(verified_acc_rh_gpuh - br_acc_f) > 1e-4 + 1e-9:
                    raise ValueError(
                        f"accounted reconciled harvest actual_gpuh ({verified_acc_rh_gpuh:.6f}) does not match "
                        f"Bridge settled actual_gpuh ({rk_row_acc_rh.get('actual_gpuh')!r}) for {request_id}"
                    )
        if accounted_ok and not allow_verified_science_harvest:
            bstate_acc_sh = self.state()
            rk_row_acc_sh = (bstate_acc_sh.get("by_request_key") or {}).get(request_id) or {}
            rsh_acc = rk_row_acc_sh.get("reconciled_science_harvest")
            if isinstance(rsh_acc, dict):
                expected_acc_sids = [str(tid) for tid in (rsh_acc.get("task_ids") or []) if str(tid)]
                if not expected_acc_sids or set(expected_acc_sids) != verified_acc_sh_ids:
                    raise ValueError(
                        f"accounted science harvest task set incomplete or missing in gpu_tasks.json for {request_id}: "
                        f"expected={sorted(set(expected_acc_sids))}, verified={sorted(verified_acc_sh_ids)}"
                    )
                br_acc_sf = _safe_finite_float(rk_row_acc_sh.get("actual_gpuh"))
                if br_acc_sf is None or abs(verified_acc_sh_gpuh - br_acc_sf) > 1e-4 + 1e-9:
                    raise ValueError(
                        f"accounted science harvest actual_gpuh ({verified_acc_sh_gpuh:.6f}) does not match "
                        f"Bridge settled actual_gpuh ({rk_row_acc_sh.get('actual_gpuh')!r}) for {request_id}"
                    )
        if allow_verified_reconciled_harvest:
            bstate = self.state()
            rk_row = (bstate.get("by_request_key") or {}).get(request_id) or {}
            rh = rk_row.get("reconciled_harvest")
            expected_ids = [str(tid) for tid in ((rh or {}).get("task_ids") or []) if str(tid)]
            if not expected_ids or set(expected_ids) != verified_rh_ids:
                raise ValueError(
                    f"reconciled harvest task set incomplete or missing in gpu_tasks.json for {request_id}: "
                    f"expected={sorted(set(expected_ids))}, verified={sorted(verified_rh_ids)}"
                )
            bridge_actual_f = _safe_finite_float(rk_row.get("actual_gpuh"))
            if bridge_actual_f is None or abs(verified_rh_gpuh - bridge_actual_f) > 1e-4 + 1e-9:
                raise ValueError(
                    f"reconciled harvest GPU queue actual_gpuh ({verified_rh_gpuh:.6f}) does not match "
                    f"Bridge settled actual_gpuh ({rk_row.get('actual_gpuh')!r}) for {request_id}"
                )
        if allow_verified_science_harvest:
            bstate = self.state()
            rk_row = (bstate.get("by_request_key") or {}).get(request_id) or {}
            rsh = rk_row.get("reconciled_science_harvest")
            expected_ids = [str(tid) for tid in ((rsh or {}).get("task_ids") or []) if str(tid)]
            if not expected_ids or set(expected_ids) != verified_sh_ids:
                raise ValueError(
                    f"science harvest task set incomplete or missing in gpu_tasks.json for {request_id}: "
                    f"expected={sorted(set(expected_ids))}, verified={sorted(verified_sh_ids)}"
                )
            bridge_actual_f = _safe_finite_float(rk_row.get("actual_gpuh"))
            if bridge_actual_f is None or abs(verified_sh_gpuh - bridge_actual_f) > 1e-4 + 1e-9:
                raise ValueError(
                    f"science harvest GPU queue actual_gpuh ({verified_sh_gpuh:.6f}) does not match "
                    f"Bridge settled actual_gpuh ({rk_row.get('actual_gpuh')!r}) for {request_id}"
                )

    def verify_collected_gpu_cost(self, topic, request_id, reported_gpu_hours, *, budget_gpu_hours=0.0):
        """Cross-check self-reported execution GPUh against gpu_tasks.json; raise ResourceCostMismatch on discrepancy."""
        import math

        def _fin(v):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return False
            try:
                return math.isfinite(float(v))
            except OverflowError:
                return False

        if not _fin(reported_gpu_hours) or float(reported_gpu_hours) < 0.0:
            raise ResourceCostMismatch(
                f"execution receipt for {request_id} has invalid non-finite or negative gpuh={reported_gpu_hours!r}"
            )
        rep_gpuh = float(reported_gpu_hours)
        path = self.state_path.parent / "gpu_tasks.json"
        if not path.exists():
            budget_f = _safe_finite_float(budget_gpu_hours) if budget_gpu_hours is not None else 0.0
            if budget_f is None or budget_f > 0.0:
                raise ResourceCostMismatch(
                    f"gpu_tasks.json is missing while verifying collected GPU cost for {request_id}; "
                    "cost marked unknown for reconciliation"
                )
            return rep_gpuh
        try:
            tasks = read_object(path.read_bytes()).get("tasks")
        except (OSError, ValueError) as exc:
            raise ResourceCostMismatch(
                f"gpu_tasks.json unreadable while verifying collected GPU cost for {request_id}: {exc}"
            ) from None
        if not isinstance(tasks, list) or not all(isinstance(row, dict) for row in tasks):
            raise ResourceCostMismatch(
                f"gpu_tasks.json has invalid tasks payload while verifying collected GPU cost for {request_id}"
            )
        bstate_vc = self.state()
        by_rk_vc = bstate_vc.get("by_request_key") if isinstance(bstate_vc, dict) else None
        known_rks_vc = set(by_rk_vc) if isinstance(by_rk_vc, dict) else set()
        matched = [
            row for row in tasks
            if isinstance(row, dict) and queue_row_belongs_to(row, request_id, known_requests=known_rks_vc)
        ]
        if not matched:
            return rep_gpuh

        total_min_gpuh = 0.0
        executed_gpu_ids: list[str] = []
        for row in matched:
            tid = str(row.get("id") or "<unknown>")
            status = row.get("status")
            if status in {"pending", "queued", "running", "allocating"} or row.get("reconcile_needed") is True:
                raise ResourceCostMismatch(
                    f"GPU queue row {tid} for {request_id} is still active or reconcile_needed (status={status!r}); "
                    "cannot accept self-reported GPU cost"
                )
            if status not in {"done", "failed", "cancelled"}:
                raise ResourceCostMismatch(
                    f"GPU queue row {tid} for {request_id} has unexpected status={status!r}; "
                    "cost marked unknown for reconciliation"
                )
            if (self._row_is_verified_zero_cost_cancelled(row, request_id)
                    or self._row_is_verified_zero_cost_pre_staging_failed(row, request_id)):
                continue

            recs = row.get("attempt_records") or []
            if not isinstance(recs, list):
                raise ResourceCostMismatch(f"GPU queue row {tid} for {request_id} has malformed attempt_records")
            raw_attempts = row.get("attempts")
            cur_attempt = (
                raw_attempts
                if isinstance(raw_attempts, int) and not isinstance(raw_attempts, bool) and raw_attempts > 0
                else None
            )
            raw_hist = row.get("history")
            if raw_hist is not None and not isinstance(raw_hist, list):
                raise ResourceCostMismatch(f"GPU queue row {tid} for {request_id} has malformed history")
            has_unbound_retry = any(
                (not isinstance(ev, dict)) or (ev.get("ev") == "retry" and ev.get("bound_resume") is False)
                for ev in (raw_hist or [])
            )
            positive_rec_walls: list[float] = []
            prior_rec_walls: list[float] = []
            non_resumed_prior_walls: list[float] = []
            non_resumed_all_walls: list[float] = []
            for r_idx, r in enumerate(recs):
                if not isinstance(r, dict):
                    raise ResourceCostMismatch(f"GPU queue row {tid} for {request_id} has malformed attempt_record")
                rw = r.get("wall_s")
                if _fin(rw) and float(rw) > 0.0:
                    w = float(rw)
                    positive_rec_walls.append(w)
                    is_resumed_bound = (r.get("resumed") is True and not has_unbound_retry)
                    if not is_resumed_bound:
                        non_resumed_all_walls.append(w)
                    r_att = r.get("attempt")
                    is_final = (
                        r_idx == len(recs) - 1
                        and cur_attempt is not None
                        and isinstance(r_att, int)
                        and not isinstance(r_att, bool)
                        and r_att == cur_attempt
                    )
                    if not is_final:
                        prior_rec_walls.append(w)
                        if not is_resumed_bound:
                            non_resumed_prior_walls.append(w)

            raw_actual = row.get("actual_gpuh")
            if raw_actual is not None:
                if not _fin(raw_actual) or float(raw_actual) < 0.0:
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} has invalid actual_gpuh={raw_actual!r}"
                    )
                actual_val = float(raw_actual)
            else:
                actual_val = None

            est_val = float(row["est_gpuh"]) if _fin(row.get("est_gpuh")) else 0.0
            vram_val = float(row["vram_mib"]) if _fin(row.get("vram_mib")) else 0.0

            # Only accumulate verified GPU execution durations (settled actual_gpuh or SHA-bound harvest/remote duration)
            # plus non-resumed prior attempts; never trust unsigned local harvest files when result_sha256 is absent.
            harvest_wall_s = 0.0
            exp_sha = str(row.get("result_sha256") or "").lower()
            argv = row.get("argv")
            if exp_sha:
                if not (isinstance(argv, list) and all(isinstance(tok, str) for tok in argv) and hasattr(self.host, "_resolve_task_local_json")):
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} cannot verify SHA-bound harvest path"
                    )
                try:
                    lj = self.host._resolve_task_local_json(argv, self.repository)
                except (OSError, ValueError):
                    lj = None
                if lj is None or not os.path.lexists(lj):
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} missing SHA-bound harvest file"
                    )
                if not lj.is_file() or lj.resolve() != lj or not lj.resolve().is_relative_to(self.repository.resolve()):
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} has redirected/invalid harvest path"
                    )
                try:
                    raw_lj = lj.read_bytes()
                except OSError as exc:
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} unreadable SHA-bound harvest file: {exc}"
                    ) from None
                if digest(raw_lj) != exp_sha:
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} harvest sha256 mismatch"
                    )
                try:
                    hobj = read_object(raw_lj)
                except ValueError as exc:
                    raise ResourceCostMismatch(
                        f"GPU queue row {tid} for {request_id} unreadable SHA-bound harvest JSON: {exc}"
                    ) from None
                harvest_wall_s = _extract_harvest_wall_seconds(
                    hobj,
                    strict=True,
                    exc_cls=ResourceCostMismatch,
                    label=f"GPU queue row {tid} for {request_id}",
                )
                _validate_harvest_cpu_seconds(
                    hobj,
                    strict=True,
                    exc_cls=ResourceCostMismatch,
                    label=f"GPU queue row {tid} for {request_id}",
                )
            remote_dur_s = 0.0
            if (exp_sha and str(row.get("node") or "") in ("colab-g1", "boden-4090d")
                    and hasattr(self.host, "_read_g1_remote_duration")):
                try:
                    _, r_dur = self.host._read_g1_remote_duration(self.repository, tid, request_id, exp_sha)
                    if _fin(r_dur) and float(r_dur) > 0.0:
                        remote_dur_s = float(r_dur)
                except (OSError, ValueError):
                    remote_dur_s = 0.0
            verified_exec_s = max(harvest_wall_s, remote_dur_s)

            if actual_val is not None and actual_val > 0.0:
                if verified_exec_s > 0.0:
                    min_from_exec = (verified_exec_s + sum(non_resumed_prior_walls)) / 3600.0
                    if status in {"failed", "cancelled"} and not exp_sha and positive_rec_walls:
                        min_from_exec = max(min_from_exec, sum(positive_rec_walls) / 3600.0)
                elif positive_rec_walls and not self._row_is_verified_reconciled_harvest(row, request_id):
                    min_from_exec = sum(positive_rec_walls) / 3600.0
                else:
                    min_from_exec = 0.0
                total_min_gpuh += max(actual_val, min_from_exec)
                executed_gpu_ids.append(tid)
                continue

            if verified_exec_s > 0.0:
                eff_exec_s = verified_exec_s + sum(non_resumed_prior_walls)
                if status in {"failed", "cancelled"} and not exp_sha and positive_rec_walls:
                    eff_exec_s = max(eff_exec_s, sum(positive_rec_walls))
                total_min_gpuh += eff_exec_s / 3600.0
                executed_gpu_ids.append(tid)
            elif positive_rec_walls:
                # Neither settled actual_gpuh nor verified execution duration exists: match host fallback sum(rec_walls).
                total_min_gpuh += sum(positive_rec_walls) / 3600.0
                executed_gpu_ids.append(tid)
            elif status == "done" and (est_val > 0.0 or vram_val > 0.0):
                executed_gpu_ids.append(tid)

        if executed_gpu_ids and rep_gpuh <= 0.0:
            raise ResourceCostMismatch(
                f"GPU queue records executed GPU task(s) {executed_gpu_ids} for {request_id}, "
                f"but receipt self-reported gpuh={rep_gpuh}; cost marked unknown for reconciliation"
            )
        tol_gpuh = max(0.005, 0.02 * total_min_gpuh)
        if total_min_gpuh > 0.0 and rep_gpuh + tol_gpuh < total_min_gpuh:
            raise ResourceCostMismatch(
                f"GPU queue verified execution cost ({total_min_gpuh:.6f} GPUh across {executed_gpu_ids}) exceeds "
                f"self-reported gpuh ({rep_gpuh:.6f}) for {request_id}; cost marked unknown for reconciliation"
            )
        return rep_gpuh

    def mark_unknown_cost(self, request_id, reason, *, preserve_actual_gpuh=False):
        """Record unknown cost (status=reconcile_needed) in Bridge state for reconciliation.

        When preserve_actual_gpuh=True (e.g. GPU cost verified but cpu_seconds omitted), keep existing actual_gpuh intact.
        """
        from general_store import atomic, encoded

        note_tag = f"cost_mismatch: {str(reason)[:240]}"

        def _apply(st):
            rk_row = (st.get("by_request_key") or {}).get(request_id)
            if isinstance(rk_row, dict):
                if not preserve_actual_gpuh:
                    rk_row["actual_gpuh"] = None
                rk_row["status"] = "reconcile_needed"
                old = str(rk_row.get("note") or "")
                if note_tag not in old:
                    rk_row["note"] = f"{old} | {note_tag}".strip(" |")
                mid = rk_row.get("primary_mail")
                job = (st.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
                if isinstance(job, dict):
                    if not preserve_actual_gpuh:
                        job["actual_gpuh"] = None
                    job["status"] = "reconcile_needed"
                    jold = str(job.get("note") or "")
                    if note_tag not in jold:
                        job["note"] = f"{jold} | {note_tag}".strip(" |")

        if (hasattr(self.host, "_mutate") and hasattr(self.host, "QUEUE_DIR")
                and Path(self.host.QUEUE_DIR).resolve() == self.state_path.parent.resolve()):
            self.host._mutate(_apply)
        elif self.state_path.is_file():
            st = read_object(self.state_path.read_bytes())
            _apply(st)
            atomic(self.state_path, encoded(st))

    def lane(self, direction):
        queue = self.state_path.parent
        raw = json.loads((queue / "nv_lanes.json").read_text(encoding="utf-8-sig"))
        lanes = raw if isinstance(raw, list) else raw["lanes"]
        found = [lane for lane in lanes if lane.get("name") == direction and lane.get("active", True) is True]
        if len(found) != 1 or not isinstance(found[0].get("cid"), str) or not found[0]["cid"].strip():
            raise ValueError("no unique active origin lane/session in the deployed queue registry")
        managers = self.host.ar_mail.manager_names(queue)
        return found[0]["cid"], self.host.ar_mail.lane_owner(found[0], managers)

    def unused_delivery(self, record):
        path = self.repository / record["request"]
        state = self.state()
        if (record["id"] in state.get("by_request_key", {})
                or any(Path(job.get("request", "")).resolve() == path
                       for job in state.get("jobs", {}).values())):
            raise ValueError("Bridge host already knows this request; reconcile its original delivery")
        for mail in self.host.ar_mail.inbox("gpt", include_done=True, qdir=self.state_path.parent):
            for ref in mail.get("refs") or []:
                pointer = Path(ref)
                if not pointer.is_absolute():
                    pointer = self.repository / pointer
                if pointer.resolve() == path:
                    raise ValueError("existing Bridge mailbox record; reconcile the original delivery")

    def expired_readonly(self, record, *, allow_terminal_done=False):
        """Observe an expired (or terminally done invalid-receipt) request that can no longer start a host attempt."""
        contract = record["contract"]
        if (record["role"] not in {"plan", "accept"} or contract.get("sandbox_mode") != "read-only"
                or contract.get("allow_gpu") is not False or contract.get("allow_write") is not False
                or contract.get("budget_gpuh") != 0):
            raise ValueError("only an expired read-only planning or acceptance request can be replaced")
        path = self.repository / record["request"]
        if path.resolve() != path or digest(path.read_bytes()) != record["request_sha256"]:
            raise ValueError("original Bridge request changed")
        parsed = self.host.parse_request(path)
        if self.host.compute_evidence_digest(parsed["meta"], parsed["body"], path, self.repository) != record["evidence_digest"]:
            raise ValueError("frozen Bridge evidence changed")
        due = self.host._parse_due(parsed["meta"].get("due"))
        if due is None:
            raise ValueError("original read-only Bridge deadline has not expired")
        expired = due < datetime.now(timezone.utc).timestamp()
        if not expired and not allow_terminal_done:
            raise ValueError("original read-only Bridge deadline has not expired")
        state = self.state(required=True)
        jobs, by_request = state.get("jobs"), state.get("by_request_key")
        if not all(isinstance(mapping, dict) and all(isinstance(row, dict) for row in mapping.values())
                   for mapping in (jobs, by_request)):
            raise ValueError("original Bridge host state is invalid; reconcile the original")
        request = by_request.get(record["id"], {})
        matches = [(mail, job) for mail, job in jobs.items()
                   if Path(job.get("request", "")).resolve() == path]
        if len(matches) > 1:
            raise ValueError("multiple original host jobs need reconciliation")
        mail, job = matches[0] if matches else (None, {})
        status = job.get("status")
        if (request and (request.get("primary_mail") != mail or request.get("status") != status
                         or request.get("topic") != record["topic"] or request.get("kind") != record["kind"]
                         or request.get("evidence_digest") != record["evidence_digest"]
                         or request.get("attempt_id") != job.get("attempt_id"))
                or (job and not request and (status, job.get("attempts"), job.get("verdict")) != ("done", 0, "BLOCKED"))
                or (job and job.get("sender") != record["direction"])
                or (job and record.get("mail") and record["mail"]["id"] != mail)
                or status not in {None, "running", "retry", "reconcile_needed", "done"}):
            raise ValueError("original host request or attempt is inconsistent")
        if not expired and not (status == "done" and job.get("reply_sent") is True and job.get("mail_acked") is True):
            raise ValueError("original read-only Bridge deadline has not expired")
        if status == "running":
            pid = job.get("pid")
            if type(pid) is not int or pid <= 0 or self.host._pid_alive(pid):
                raise ValueError("original reviewer may still be running")
        reply = path.with_name("reply.json")
        if reply.resolve() != reply:
            raise ValueError("redirected original Bridge reply")
        return {"status": status, "mail": mail, "attempt": job.get("attempt_id"),
                "verdict": job.get("verdict"), "rc": job.get("rc"),
                "counted_analyzes": sorted(rid for rid, row in by_request.items()
                                           if row.get("kind") == "analyze"
                                           and str(row.get("topic", "")).strip().casefold() == record["topic"].casefold()
                                           and row.get("status") != "rejected"),
                "reply_sha256": digest(reply.read_bytes()) if reply.is_file() else None}

    def receipt(self, record, status, *, attempt=None, check_due=True):
        path = self.repository / record["request"]
        if path.resolve() != path or digest(path.read_bytes()) != record["request_sha256"]:
            raise ValueError("original Bridge request changed")
        parsed = self.host.parse_request(path)
        meta = parsed["meta"]
        expected = record["evidence_digest"]
        if self.host.compute_evidence_digest(meta, parsed["body"], path, self.repository) != expected:
            raise ValueError("frozen Bridge evidence changed")
        if status == "running" and check_due:
            due = self.host._parse_due(meta.get("due"))
            if due is None or due <= datetime.now(timezone.utc).timestamp():
                raise ValueError("Bridge execution request expired")
        state = self.state(required=True)
        request = state.get("by_request_key", {}).get(record["id"], {})
        job = state.get("jobs", {}).get(request.get("primary_mail"), {})
        contract = job.get("contract", {})
        frozen_contract = record["contract"]
        accepted = request.get("attempt_id")
        binding = record.get("local_handoff")
        origin_matches = (job.get("sender") == record["direction"] if binding is None else
                          job.get("sender") == "codex-local" and job.get("local_handoff") == binding)
        if (request.get("status") != status or job.get("status") != status
                or (record.get("mail") and record["mail"]["id"] != request.get("primary_mail"))
                or not isinstance(accepted, str) or not ATTEMPT.fullmatch(accepted)
                or job.get("attempt_id") != accepted or (attempt is not None and accepted != attempt)
                or Path(job.get("request", "")).resolve() != path.resolve()
                or not origin_matches
                or request.get("topic") != record["topic"] or request.get("kind") != record["kind"]
                or request.get("evidence_digest") != expected
                or ("execution_route" in frozen_contract and (
                    contract.get("execution_route") != frozen_contract["execution_route"]
                    or contract.get("route") != frozen_contract["route"]))
                or ("planning_route" in frozen_contract and (
                    contract.get("planning_route") != frozen_contract["planning_route"]
                    or contract.get("planning_packet_sha256") != frozen_contract["planning_packet_sha256"]
                    or contract.get("route") != frozen_contract["route"]))
                or any(contract.get(name) != frozen_contract[name] for name in (
                    "id", "topic", "kind", "evidence_digest", "from", "budget_gpuh", "allow_gpu", "allow_write"))):
            raise ValueError(f"Bridge does not record this exact request/attempt as {status}; reconcile the original")
        return path, job, accepted

    def reply(self, record, *, require_delivery=True):
        path, job, attempt = self.receipt(record, "done")
        reply_path = path.parent / "reply.json"
        attempt_path = path.parent / "attempts" / attempt
        if (reply_path.resolve() != reply_path or attempt_path.resolve() != attempt_path
                or any(p.resolve() != p for p in (attempt_path / "reply.json", attempt_path / "last_message.txt"))):
            raise ValueError("redirected Bridge receipt or original attempt")
        published = read_object(reply_path.read_bytes())
        original = self.host._valid_attempt_reply(
            attempt_path, record["contract"], attempt)
        allowed_verdicts = {"OK", "DONE"}
        general_payload = published.get("general")
        accept_with_closeout = (
            record.get("role") == "accept"
            and isinstance(general_payload, dict)
            and isinstance(general_payload.get("acceptance"), dict)
            and isinstance(general_payload.get("closeout"), dict)
        )
        local_blocked = bool(record.get("local_handoff") and record.get("role") in {"plan", "accept"}
                             and published.get("verdict") == "BLOCKED" and not accept_with_closeout)
        if (record.get("role") == "execution"
                and isinstance(general_payload, dict)
                and general_payload.get("outcome") in {"infrastructure", "not_run"}):
            allowed_verdicts = {"OK", "DONE", "BLOCKED"}
        elif accept_with_closeout or local_blocked:
            allowed_verdicts = {"OK", "DONE", "BLOCKED"}
        if (job.get("rc") != 0 or (record.get("local_handoff") and not job.get("local_receipt"))
                or (require_delivery and not record.get("local_handoff") and (
                job.get("reply_sent") is not True or job.get("mail_acked") is not True))
                or not isinstance(original, dict) or published != original
                or job.get("verdict") != published.get("verdict") or published.get("verdict") not in allowed_verdicts
                or (published.get("verdict") != "BLOCKED" and not accept_with_closeout and any(
                    isinstance(finding, dict) and finding.get("severity") == "fatal"
                    for finding in published.get("findings", [])))):
            raise ValueError("Bridge reply is missing, failed, fatal, unacknowledged, or differs from its actual attempt")
        if local_blocked:
            if isinstance(general_payload, dict) and (
                    general_payload.get("role") != record["role"]
                    or general_payload.get("packet_sha256") != record["packet"]["sha256"]):
                raise ValueError("blocked Bridge reply does not bind this research packet and role")
            reason = str(published.get("summary", "")).strip()[:500]
            raise ValueError(reason or "原只读回执未给出阻塞原因")
        summary = published.get("general", published.get("summary"))
        if isinstance(summary, str):
            summary = read_object(summary.encode("utf-8"))
        elif isinstance(summary, dict):
            summary = read_object(json.dumps(summary, ensure_ascii=False).encode("utf-8"))
        else:
            raise ValueError("Bridge reply lacks the structured summary")
        return summary, published, reply_path

    def rejected(self, record):
        path = self.repository / record["request"]
        if digest(path.read_bytes()) != record["request_sha256"]:
            raise ValueError("original Bridge request changed")
        state = self.state(required=True)
        published = read_object((path.parent / "reply.json").read_bytes())
        matching = [job for job in state.get("jobs", {}).values()
                    if Path(job.get("request", "")).resolve() == path.resolve()
                    and job.get("sender") == record["direction"] and job.get("status") == "done"
                    and job.get("verdict") == "BLOCKED" and job.get("reply_sent") is True
                    and job.get("mail_acked") is True]
        if (len(matching) != 1 or published.get("id") != record["id"] or published.get("kind") != record["kind"]
                or published.get("verdict") != "BLOCKED"):
            raise ValueError("no definitive original Bridge rejection; leave unresolved for reconciliation")
        job = matching[0]
        if job.get("attempts") == 0:
            confirmed = published.get("gpuh_status") == "zero_not_dispatched"
        else:
            path, job, attempt = self.receipt(record, "done")
            original = self.host._valid_attempt_reply(path.parent / "attempts" / attempt, record["contract"], attempt)
            confirmed = record["role"] != "execution" or original == published
        if not confirmed or (record["role"] == "execution" and (
                type(published.get("gpuh")) not in (int, float) or published["gpuh"] != 0)):
            raise ValueError("original execution cost or rejection is uncertain; retain reservation")
        return path.parent / "reply.json"
