"""Advance a one-time general handoff on the existing GPT Bridge worker."""

import base64
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess

from general import RESOURCES, add_costs, effective_budget, exceeds, pointer, timestamp
from general_bridge import (
    HARVEST_INFRA_STATUSES,
    ResourceCostMismatch,
    _STD_BRIDGE_RK_RE,
    _note_is_ambiguous_for_request,
    queue_row_belongs_to,
)
from general_store import atomic, encoded, evidence, immutable, lock, scoped
from plan_gate import read_object
from plan_science import description, fields, merge_acceptance_opportunities, text
from plan_strategy import digest, stopped, utc_stamp


HANDOFF = "codex_handoff.json"
HANDOFF_TX = "handoff_tx.json"
RESULT = "codex_result.json"
REOPEN_TX = "reopen_tx.json"

REVIEW_KIND_ENGINEERING = "engineering"
REVIEW_KIND_SCIENTIFIC = "scientific"
MAX_CONSECUTIVE_ENG_RETRIES = 4
MAX_ENG_SINGLE_GPUH = 0.15
MAX_ENG_STREAK_GPUH = 0.35
_GPUH_EPS = 1e-9
_CODE_EXTS = {".py", ".sh", ".ps1", ".cu", ".cpp", ".c", ".h"}
_WORK_SEG_RE = re.compile(r"gpt-work/[A-Za-z0-9._-]+/")


_DISPUTED_QUEUE_RE = re.compile(
    r"^([A-Za-z0-9._-]+): queue_reconcile_required disputed_tasks=([A-Za-z0-9_,@.-]+) \|"
)


_DISPUTED_TOKEN_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _argv_task_flag_matches(row, av, cgr):
    """Ensure argv --task/--task= (when present) never contradicts argv_task, codex_general.request, or note-only binding."""
    argv = row.get("argv")
    if argv is None:
        return True
    if not isinstance(argv, list) or not all(isinstance(tok, str) for tok in argv):
        return False
    task_vals = []
    for idx_a, tok_a in enumerate(argv):
        if tok_a == "--task":
            if idx_a + 1 >= len(argv):
                return False
            task_vals.append(argv[idx_a + 1].strip())
        elif tok_a.startswith("--task="):
            task_vals.append(tok_a.split("=", 1)[1].strip())
    if len(task_vals) > 1:
        return False
    if not task_vals:
        return True
    tok = task_vals[0]
    if not tok:
        return False
    if av:
        return tok == av
    if cgr:
        return tok == cgr
    return False


def _disputed_queue_task_ids(controller, topic, request_ids, *, tasks_snapshot=None, known_requests=None):
    """Collect task IDs + original binding snapshots (tid@orig_rk or tid@TOPIC) from gpu_tasks.json."""
    if isinstance(request_ids, str):
        req_set = {request_ids} if request_ids else set()
    else:
        req_set = {str(r) for r in (request_ids or ()) if isinstance(r, str) and r}
    if tasks_snapshot is False:
        return None
    if tasks_snapshot == "UNPARSEABLE":
        return ["UNPARSEABLE@CONFLICT"]
    if tasks_snapshot is None:
        path = controller.bridge.state_path.parent / "gpu_tasks.json"
        if not path.is_file():
            return None
        try:
            tasks = read_object(path.read_bytes()).get("tasks")
        except (OSError, ValueError):
            return ["UNPARSEABLE@CONFLICT"]
    else:
        tasks = tasks_snapshot
    if not isinstance(tasks, list):
        return ["UNPARSEABLE@CONFLICT"]
    if known_requests is None:
        bstate_d = controller.bridge.state()
        by_rk_d = bstate_d.get("by_request_key") if isinstance(bstate_d, dict) else None
        known_rks = set(by_rk_d) if isinstance(by_rk_d, dict) else set()
    else:
        known_rks = set(known_requests)
    all_rks = sorted(req_set | known_rks)
    by_tid: dict[str, str] = {}
    has_unparseable = False
    for row in tasks:
        if not isinstance(row, dict):
            has_unparseable = True
            continue
        matched_rks = [r for r in sorted(req_set) if queue_row_belongs_to(row, r, known_requests=all_rks)]
        same_req = bool(matched_rks)
        same_active = row.get("topic") == topic and (
            row.get("status") in {"pending", "queued", "running", "allocating"}
            or row.get("reconcile_needed") is True
        )
        if same_req or same_active:
            raw_tid = row.get("id")
            if not isinstance(raw_tid, str) or not raw_tid or raw_tid != raw_tid.strip() or not _DISPUTED_TOKEN_PART_RE.fullmatch(raw_tid):
                has_unparseable = True
                continue
            tid = raw_tid
            raw_av = row.get("argv_task")
            cg = row.get("codex_general")
            if raw_av is not None and (not isinstance(raw_av, str) or raw_av != raw_av.strip()):
                bind = "CONFLICT"
            elif cg is not None and not isinstance(cg, dict):
                bind = "CONFLICT"
            else:
                av = raw_av or ""
                raw_cgr = cg.get("request") if isinstance(cg, dict) else None
                if raw_cgr is not None and (not isinstance(raw_cgr, str) or raw_cgr != raw_cgr.strip()):
                    bind = "CONFLICT"
                else:
                    cgr = raw_cgr or ""
                    note_s = row.get("note")
                    matched_all = [r for r in all_rks if queue_row_belongs_to(row, r, known_requests=all_rks)]
                    if (av and cgr and av != cgr) or not _argv_task_flag_matches(row, av, cgr):
                        bind = "CONFLICT"
                    elif cgr:
                        bind = cgr if _DISPUTED_TOKEN_PART_RE.fullmatch(cgr) else "CONFLICT"
                    elif av and (av in all_rks or _STD_BRIDGE_RK_RE.fullmatch(av)):
                        bind = av if _DISPUTED_TOKEN_PART_RE.fullmatch(av) else "CONFLICT"
                    elif len(matched_all) == 1:
                        cand_b = matched_all[0]
                        if (not _note_is_ambiguous_for_request(note_s, cand_b, all_rks)
                                and _DISPUTED_TOKEN_PART_RE.fullmatch(cand_b)):
                            bind = cand_b
                        else:
                            bind = "CONFLICT"
                    elif len(matched_all) > 1:
                        bind = "CONFLICT"
                    else:
                        bind = "CONFLICT" if _note_is_ambiguous_for_request(note_s, "", all_rks) else "TOPIC"
            if tid in by_tid and by_tid[tid] != bind:
                by_tid[tid] = "CONFLICT"
            else:
                by_tid[tid] = bind
    if has_unparseable:
        by_tid["UNPARSEABLE"] = "CONFLICT"
    return [f"{tid}@{by_tid[tid]}" for tid in sorted(by_tid)] if by_tid else None


def _accounted_gpuh_for_historical_request(state, request_id):
    """Return GPU-hours already booked into state['spent'] for a historical request prior to history[-1]."""
    total = 0.0
    history = state.get("history") or []
    for entry in history[:-1]:
        if not isinstance(entry, dict):
            continue
        for slot in (entry.get("items") or {}).values():
            if not isinstance(slot, dict) or slot.get("request") != request_id:
                continue
            if slot.get("status") not in {"reported", "not_run"}:
                continue
            gv = _safe_nonneg_float((slot.get("cost") or {}).get("gpu_hours", 0.0))
            if gv is not None:
                total += gv
    for rb in (state.get("reopened_batches") or []):
        if not isinstance(rb, dict):
            continue
        rac = rb.get("reconciled_actual_costs")
        if isinstance(rac, dict) and request_id in rac:
            entry_rac = rac.get(request_id)
            raw_gv = entry_rac.get("actual_gpuh", entry_rac.get("gpu_hours")) if isinstance(entry_rac, dict) else entry_rac
            gv = _safe_nonneg_float(raw_gv)
            if gv is not None:
                total += gv
    return round(total, 6)


def _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map, slot, req_id, *, science: bool):
    """Verify parent + isolated reply.json integrity before archiving/booking a host-reconciled harvest."""
    rec = (state.get("requests") or {}).get(req_id)
    rk_row = by_rk.get(req_id)
    if not isinstance(rec, dict) or not isinstance(rk_row, dict):
        raise ValueError(f"missing request or Bridge record for reconciled harvest {req_id}")
    mid = rk_row.get("primary_mail")
    job = jobs_map.get(mid) if isinstance(mid, str) else None
    if not isinstance(job, dict):
        raise ValueError(f"missing Bridge job record for reconciled harvest {req_id}")
    slot_attempt = slot.get("attempt") or rk_row.get("attempt_id")
    proof = rk_row.get("reconciled_science_harvest" if science else "reconciled_harvest")
    if not isinstance(proof, dict):
        raise ValueError(f"missing reconciled harvest proof for {req_id}")
    actual_f = _safe_nonneg_float(rk_row.get("actual_gpuh"))
    if actual_f is None or actual_f <= 0.0:
        raise ValueError(f"reconciled harvest for {req_id} requires positive finite actual_gpuh")
    if "cpu_seconds" not in proof:
        raise ValueError(f"reconciled harvest proof for {req_id} missing explicit cpu_seconds")
    cpu_f = _safe_nonneg_float(proof.get("cpu_seconds"))
    if cpu_f is None:
        raise ValueError(f"reconciled harvest proof for {req_id} requires non-negative finite cpu_seconds")
    is_legacy_done_s = (not science and bool(proof.get("legacy_done_null_cost")))
    controller._verify_null_cost_replies(
        rec,
        req_id,
        slot_attempt,
        allowed_outcomes=(
            {"completed"}
            if science
            else ({"infrastructure", "not_run"} if is_legacy_done_s else {"infrastructure", "not_run", "completed"})
        ),
        override_allowed=(proof.get("null_cost_reply_override") is True),
        err_no_override="attempt already produced a reply.json; collect or audit its original result",
        err_invalid="attempt already produced an unverified or complete-cost reply.json; collect or audit its original result",
        redirect_label="during archived harvest verification",
        expected_parent_sha=job.get("reply_sha256"),
        expected_attempt_sha=proof.get("verified_attempt_reply_sha256"),
        expected_truncated_sha=proof.get("ignored_truncated_attempt_reply_sha256"),
        job_rc=job.get("rc"),
        settled_actual_gpuh=actual_f,
        settled_cpu_seconds=cpu_f,
        legacy_done_null_cost=is_legacy_done_s,
    )


def _book_archived_zero_gpu_cpu_seconds(controller, next_state, batch_rec, archived_zero_rks, batch):
    """Book any positive finite cpu_seconds reported by archived zero-GPU BLOCKED/null-gpuh receipts and return a byte-hash snapshot."""
    snapshot: dict[str, dict[str, str | None]] = {}
    if not archived_zero_rks or batch is None:
        return snapshot
    slot_by_rk = {}
    unreported_rks: set[str] = set()
    for slot in (batch.get("items") or {}).values():
        if not isinstance(slot, dict) or not slot.get("request"):
            continue
        s_rid = slot["request"]
        if slot.get("status") in {"requested", "started"}:
            slot_by_rk[s_rid] = slot.get("attempt")
            unreported_rks.add(s_rid)
        elif (slot.get("status") == "reported"
              and slot.get("outcome") in {"infrastructure", "not_run"}
              and (slot.get("cost") or {}).get("gpu_hours") == 0):
            slot_by_rk[s_rid] = slot.get("attempt")
    booked_cpu_rks = set(next_state.get("booked_zero_gpu_cpu_rks") or [])
    booked_map: dict[str, float] = {}
    spent = next_state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
    bstate_cpu = controller.bridge.state()
    by_rk_cpu = bstate_cpu.get("by_request_key") if isinstance(bstate_cpu, dict) else {}
    jobs_cpu = bstate_cpu.get("jobs") if isinstance(bstate_cpu, dict) else {}
    for rid in archived_zero_rks:
        if rid not in slot_by_rk:
            continue
        rec = (next_state.get("requests") or {}).get(rid)
        if not isinstance(rec, dict) or not rec.get("request"):
            continue
        slot_att = slot_by_rk.get(rid)
        expected_ev = rec.get("evidence_digest") or (rec.get("contract") or {}).get("evidence_digest")
        expected_pkt = (rec.get("packet") or {}).get("sha256")
        req_p = controller.repository / rec["request"]
        parent_rp = req_p.with_name("reply.json")
        rk_row_c = by_rk_cpu.get(rid) if isinstance(by_rk_cpu, dict) else None
        mid_c = rk_row_c.get("primary_mail") if isinstance(rk_row_c, dict) else None
        job_c = jobs_cpu.get(mid_c) if isinstance(jobs_cpu, dict) and isinstance(mid_c, str) else None
        br_att = rk_row_c.get("attempt_id") if isinstance(rk_row_c, dict) else None
        if slot_att and br_att and slot_att != br_att:
            raise ValueError(
                f"archived zero-GPU request {rid} has conflicting slot attempt ({slot_att!r}) vs Bridge attempt ({br_att!r})"
            )
        eff_att = slot_att or br_att
        is_unpromoted_rc_fail_c = (
            not parent_rp.is_file()
            and isinstance(job_c, dict)
            and not (isinstance(job_c.get("reply_sha256"), str) and job_c.get("reply_sha256").strip())
            and job_c.get("rc") not in (None, 0)
        )
        candidates = [parent_rp]
        att_dir = req_p.parent / "attempts"
        if att_dir.is_dir():
            candidates.extend(sorted(att_dir.glob("*/reply.json")))
        rk_snap: dict[str, str | None] = {}
        parent_rel = parent_rp.relative_to(controller.repository).as_posix()
        rk_snap[parent_rel] = None
        rk_snap["__attempts_dir__"] = att_dir.relative_to(controller.repository).as_posix()
        if eff_att:
            att_rel = (att_dir / eff_att / "reply.json").relative_to(controller.repository).as_posix()
            rk_snap[att_rel] = None
        cpu_vals: list[float] = []
        for rp in candidates:
            if not os.path.lexists(rp):
                continue
            if not isinstance(rk_row_c, dict):
                raise ValueError(
                    f"archived zero-GPU request {rid} has on-disk receipt without Bridge record: {rp}"
                )
            is_parent = rp == parent_rp
            if not is_parent and eff_att and rp.parent.name != eff_att:
                if rp.is_file() and rp.resolve() == rp:
                    rk_snap[rp.relative_to(controller.repository).as_posix()] = digest(rp.read_bytes())
                continue
            if not rp.is_file() or rp.resolve() != rp:
                raise ValueError(f"archived zero-GPU receipt for {rid} is redirected or unreadable: {rp}")
            raw_b = rp.read_bytes()
            rp_rel = rp.relative_to(controller.repository).as_posix()
            rk_snap[rp_rel] = digest(raw_b)
            try:
                robj = read_object(raw_b)
            except ValueError as exc:
                if (is_unpromoted_rc_fail_c and not is_parent
                        and hasattr(controller.bridge.host, "_parse_genuine_eof_truncated_json")
                        and controller.bridge.host._parse_genuine_eof_truncated_json(
                            raw_b,
                            forbid_positive_gpuh=True,
                            expected_identity={
                                "id": rid,
                                "attempt_id": eff_att,
                                "evidence_digest": expected_ev,
                                "kind": rec.get("kind"),
                                "packet_sha256": expected_pkt,
                                "allowed_outcomes": {"infrastructure", "not_run"},
                            },
                        ) is not None):
                    continue
                raise ValueError(f"archived zero-GPU receipt for {rid} is unreadable: {exc}") from None
            gen = robj.get("general") if isinstance(robj, dict) else None
            if not (isinstance(robj, dict) and robj.get("id") == rid
                    and isinstance(gen, dict) and gen.get("role") == "execution"):
                raise ValueError(f"archived zero-GPU receipt for {rid} has invalid identity or role")
            if gen.get("outcome") not in {"infrastructure", "not_run"}:
                raise ValueError(f"archived zero-GPU receipt for {rid} has non-zero-archivable outcome={gen.get('outcome')!r}")
            raw_gv_z = robj.get("gpuh")
            if raw_gv_z is not None and not (type(raw_gv_z) in (int, float) and float(raw_gv_z) == 0.0):
                raise ValueError(f"archived zero-GPU receipt for {rid} reports non-zero gpuh={raw_gv_z!r}")
            rep_att = robj.get("attempt_id")
            rep_ev = robj.get("evidence_digest")
            if is_parent:
                if eff_att and rep_att != eff_att:
                    raise ValueError(f"archived zero-GPU parent receipt for {rid} has mismatched attempt_id")
                if expected_ev and rep_ev != expected_ev:
                    raise ValueError(f"archived zero-GPU parent receipt for {rid} has mismatched evidence_digest")
            else:
                if rep_att not in (None, "") and eff_att and rep_att != eff_att:
                    raise ValueError(f"archived zero-GPU attempt receipt for {rid} has mismatched attempt_id")
                if rep_ev not in (None, "") and expected_ev and rep_ev != expected_ev:
                    raise ValueError(f"archived zero-GPU attempt receipt for {rid} has mismatched evidence_digest")
            if expected_pkt and gen.get("packet_sha256") not in (None, "") and gen.get("packet_sha256") != expected_pkt:
                raise ValueError(f"archived zero-GPU receipt for {rid} has mismatched packet_sha256")
            raw_cv = gen.get("cpu_seconds")
            if raw_cv is not None:
                cv = _safe_nonneg_float(raw_cv)
                if cv is None:
                    raise ValueError(f"archived zero-GPU receipt for {rid} has invalid cpu_seconds={raw_cv!r}")
                if cv > 0.0:
                    cpu_vals.append(cv)
        snapshot[rid] = rk_snap
        if cpu_vals and rid in unreported_rks and rid not in booked_cpu_rks:
            add_cpu = max(cpu_vals)
            spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + add_cpu, 6)
            booked_cpu_rks.add(rid)
            booked_map[rid] = add_cpu
    if booked_map:
        next_state["booked_zero_gpu_cpu_rks"] = sorted(booked_cpu_rks)
        batch_rec["archived_zero_gpu_cpu_seconds"] = booked_map
    return snapshot


class OriginUnavailable(ValueError):
    pass


INSTRUCTIONS = {
    "plan": "本次是自主交接。probe 默认 code_edit，允许 Astra High 执行端在隔离区处理工程问题。"
            "ready 的 mainline、alternative 和 confirm 项，control 必须包含原始 subject.comparator 逐字原文。"
            "分别写明本批实测项和未测项。与获准科学协议存在冲突时交回复核；"
            "不改科学协议的纯基础设施/依赖/传输/编码小故障（单次<=0.15 GPUh、连续<=4批且累计<0.35 GPUh，实耗照记不清零）"
            "可在授权总预算内直接续修，严禁因单次付费工程失败即交回方向窗。"
            "后续批次复用 prior_batch。无值得做的实验可用 OK，general 仅带 "
            "continuation={decision:stop 或 review,reason:具体证据与判断,stage:null}。",
    "execution": "在隔离区自修实现、依赖、编码、日志和回归，优先复用现有环境与依赖缓存，安装设时限。"
                 "先复现具体故障，完成最小修复后运行原回归，当前尝试内恢复获准工作。"
                 "冻结协议、预算、基线和切分。未跑出有效科学结果时按实测报告 not_run 或 infrastructure，"
                 "并提交补丁、脚本或失败日志原件。队列入队或费用不明先对账。",
    "accept": "general 另需 continuation={decision,reason,stage}。decision 取 continue、stop 或 review。"
              "只在有证据支持的原题潜力且有余量时 continue；不改科学协议的纯基础设施/依赖/传输故障在预算与断路器内应 continue 留在 Codex 自修，"
              "保持阶段用 stage=null，已验收阶段可提出下一阶段。"
              "科学红灯、物理建模/协议冲突、重大改向、预算耗尽、连修耗尽或证据不可解时用 review；收口或止损用 stop。零 GPU 工程未跑不计科研版本。",
}


def validate_continuation(value):
    if (not fields(value, {"decision", "reason", "stage"})
            or value["decision"] not in {"continue", "stop", "review"} or not text(value["reason"])
            or (value["stage"] is not None and (value["decision"] != "continue" or not text(value["stage"])
                or "\n" in value["stage"] or len(value["stage"]) > 80))):
        raise ValueError("local acceptance requires a scoped continuation decision and reason")


def _finalize_handoff_tx(controller, area):
    """Idempotently complete or roll back an interrupted handoff commit journal."""
    tx_path = area / HANDOFF_TX
    if not tx_path.is_file():
        return False
    if tx_path.resolve() != tx_path:
        raise ValueError("redirected handoff commit journal")
    tx = read_object(tx_path.read_bytes())
    if tx.get("topic") != area.name or tx.get("schema_version") != 1:
        raise ValueError("unknown handoff commit journal identity")
    raw = base64.b64decode(tx["handoff_b64"].encode("ascii"), validate=True)
    if digest(raw) != tx.get("handoff_sha256"):
        raise ValueError("corrupted handoff commit journal")
    state = read_state(area)
    local_h = state.get("local_handoff")
    handoff_p = area / HANDOFF
    if local_h == tx["handoff_sha256"]:
        if not handoff_p.exists():
            immutable(handoff_p, raw)
        elif handoff_p.resolve() != handoff_p or digest(handoff_p.read_bytes()) != tx["handoff_sha256"]:
            raise ValueError("handoff file conflicts with handoff commit journal")
        tx_path.unlink(missing_ok=True)
        return True
    if not local_h:
        if handoff_p.exists():
            raise ValueError("handoff file exists without state local_handoff binding")
        tx_path.unlink(missing_ok=True)
        return False
    raise ValueError("handoff commit journal conflicts with state.json")


def handoff(controller, topic, research, due, extra_evidence=None):
    if utc_stamp(due) <= datetime.now(timezone.utc):
        raise ValueError("handoff deadline has expired")
    with controller.transaction(topic, shared=True) as (area, state):
        if (area / HANDOFF_TX).is_file():
            recovered = _finalize_handoff_tx(controller, area)
            state.clear()
            state.update(read_state(area))
            if recovered and state.get("local_handoff"):
                existing_raw = (area / HANDOFF).read_bytes()
                existing_auth = read_object(existing_raw)
                if (existing_auth.get("research") == research
                        and existing_auth.get("due") == due
                        and (existing_auth.get("extra_evidence") or None)
                        == (list(extra_evidence) if extra_evidence else None)):
                    return {"topic": topic, "handoff": pointer(controller.repository, area / HANDOFF),
                            "request": state["pending_plan"], "due": due}
        pack = state["pack"]
        session = os.environ.get("AUTO_RESEARCH_DIRECTION_SESSION") or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
        if (os.environ.get("AUTO_RESEARCH_MODE") != "explore"
                or os.environ.get("AUTO_RESEARCH_DIRECTION") != pack["direction"]
                or session != controller.direction_session(state)):
            raise ValueError("handoff requires the bound Antigravity direction in explore mode")
        controller.check_direction(state)
        if state.get("local_handoff"):
            raise ValueError("the once-only Codex handoff was already accepted; use status or reopen-handoff after outcome=review")
        if state["requests"] or state["batch"] or state["history"] or stopped(area, topic):
            raise ValueError("handoff is only for a fresh registration without legacy requests or a stop")
        registration = area / "registration.json"
        if registration.read_bytes() != encoded(pack):
            raise ValueError("original registration changed")
        authority = {"schema_version": 1, "topic": topic, "direction": pack["direction"],
                     "direction_session": session, "generation": state["generation"],
                     "registration": pointer(controller.repository, registration),
                     "authorization": pack["authorization"], "due": due, "research": research}
        if extra_evidence:
            authority["extra_evidence"] = list(extra_evidence)
        raw = encoded(authority)
        handoff_sha = digest(raw)
        state["local_handoff"] = handoff_sha
        local = type(controller)(controller.root, repository=controller.repository, bridge=controller.bridge,
                                 ledger=controller.ledger, local=True)
        local.prepare_plan(area, state, topic, research, due, extra_evidence=extra_evidence)
        # Durable commit journal prevents a crash between state.json and codex_handoff.json from wedging the topic.
        tx_path = area / HANDOFF_TX
        atomic(tx_path, encoded({
            "schema_version": 1,
            "topic": topic,
            "handoff_sha256": handoff_sha,
            "handoff_b64": base64.b64encode(raw).decode("ascii"),
        }))
        atomic(area / "state.json", encoded(state))
        immutable(area / HANDOFF, raw)
        tx_path.unlink(missing_ok=True)
        return {"topic": topic, "handoff": pointer(controller.repository, area / HANDOFF),
                "request": state["pending_plan"], "due": due}


def _finalize_reopen_tx(controller, area):
    """Idempotently complete an interrupted reopen commit journal before any local advance runs."""
    tx_path = area / REOPEN_TX
    if not tx_path.is_file():
        return False
    if tx_path.resolve() != tx_path:
        raise ValueError("redirected reopen commit journal")
    tx = read_object(tx_path.read_bytes())
    if tx.get("topic") != area.name or tx.get("schema_version") not in {1, 2}:
        raise ValueError("unknown reopen commit journal identity")
    archive_dir = controller.repository / tx["archive_dir"]
    if archive_dir.resolve() != archive_dir or archive_dir.parent != area / "reopens":
        raise ValueError("invalid reopen transaction archive directory")
    state_path = area / "state.json"
    state = read_state(area)
    state_raw = state_path.read_bytes()
    state_sha = digest(state_raw)
    new_raw = base64.b64decode(tx["new_handoff_b64"].encode("ascii"), validate=True)
    new_handoff = read_object(new_raw)
    if digest(new_raw) != tx["new_handoff_sha256"] or new_handoff.get("topic") != area.name:
        raise ValueError("corrupted reopen commit journal handoff")
    if tx["schema_version"] == 2:
        next_raw = base64.b64decode(tx["next_state_b64"].encode("ascii"), validate=True)
        next_state = read_object(next_raw)
        if (digest(next_raw) != tx["next_state_sha256"]
                or state_sha not in {tx["previous_state_sha256"], tx["next_state_sha256"]}
                or next_state.get("local_handoff") != tx["new_handoff_sha256"]
                or next_state["pack"]["topic"] != area.name):
            raise ValueError("reopen commit journal conflicts with the original or next topic state")
    else:
        # The old journal has no replayable state. It can only finish a proven committed state.
        if state.get("local_handoff") != tx["new_handoff_sha256"]:
            raise OriginUnavailable("legacy reopen journal cannot prove state was committed")
        next_state = state
        next_raw = state_raw
    committed = (next_state.get("local_reopens") or [{}])[-1]
    if (committed.get("archive_dir") != tx["archive_dir"]
            or committed.get("new_handoff_sha256") != tx["new_handoff_sha256"]
            or committed.get("index") != tx["reopen_index"]):
        raise ValueError("reopen commit journal does not match the approved handoff")
    previous = {
        HANDOFF: committed.get("previous_handoff_sha256"),
        RESULT: committed.get("previous_result_sha256"),
        "codex_result_delivery.json": tx.get("previous_delivery_sha256"),
    }
    preserved = []
    for fname in (HANDOFF, RESULT, "codex_result_delivery.json"):
        src = area / fname
        dst = archive_dir / fname
        if src.resolve() != src or dst.resolve() != dst:
            raise ValueError("redirected original reopen evidence")
        src_sha = digest(src.read_bytes()) if src.is_file() else None
        dst_sha = digest(dst.read_bytes()) if dst.is_file() else None
        expected = previous[fname]
        if tx["schema_version"] == 1 and fname == "codex_result_delivery.json":
            expected = dst_sha or src_sha
        new_handoff_already_written = fname == HANDOFF and src_sha == tx["new_handoff_sha256"]
        if ((src_sha is not None and src_sha != expected and not new_handoff_already_written)
                or (dst_sha is not None and dst_sha != expected)
                or expected is not None and dst_sha != expected and src_sha != expected):
            raise ValueError(f"original reopen evidence changed: {fname}")
        if src_sha == expected and expected is not None and dst_sha is None:
            preserved.append((src, dst))
    rks = list(tx.get("archived_zero_rks") or [])
    if "required_known_zero_rks" in tx:
        req_known_rks = list(tx.get("required_known_zero_rks") or [])
    else:
        rebuilt: list[str] = []
        rbs = next_state.get("reopened_batches") or []
        matching_rb = next((rb for rb in reversed(rbs) if rb.get("reopen_index") == tx.get("reopen_index")), None)
        if rks and matching_rb is None:
            raise ValueError("legacy reopen commit journal cannot prove started request identity for zero-cost archival")
        if isinstance(matching_rb, dict):
            rh_costs = matching_rb.get("reconciled_actual_costs") or {}
            for slot in ((matching_rb.get("batch") or {}).get("items") or {}).values():
                if slot.get("status") == "started":
                    rid = slot.get("request")
                    if not rid:
                        raise ValueError("archived started slot missing request id in reopen commit journal")
                    if rid not in rh_costs and rid not in rebuilt:
                        rebuilt.append(rid)
        req_known_rks = rebuilt
    allow_no_gpu = bool(tx.get("allow_unknown_without_reply"))
    if rks and hasattr(controller.bridge.host, "precheck_zero_cost_archived_requests"):
        controller.bridge.host.precheck_zero_cost_archived_requests(
            rks, allow_unknown_without_reply=allow_no_gpu, require_known_rks=req_known_rks,
        )
    receipt_snap = tx.get("archived_zero_receipt_snapshot")
    if isinstance(receipt_snap, dict):
        for rid_s, files_s in receipt_snap.items():
            if not isinstance(files_s, dict):
                raise ValueError(f"malformed archived zero-GPU receipt snapshot for {rid_s}")
            att_dir_rel = files_s.get("__attempts_dir__")
            for rel_s, exp_sha_s in files_s.items():
                if rel_s == "__attempts_dir__":
                    continue
                fp_s = scoped(controller.repository, rel_s)
                if exp_sha_s is None:
                    if os.path.lexists(fp_s):
                        raise ValueError(
                            f"archived zero-GPU receipt appeared between CPU booking and commit: {rel_s}"
                        )
                else:
                    if not fp_s.is_file() or fp_s.resolve() != fp_s:
                        raise ValueError(
                            f"archived zero-GPU receipt missing or redirected before commit: {rel_s}"
                        )
                    if digest(fp_s.read_bytes()) != str(exp_sha_s).lower():
                        raise ValueError(
                            f"archived zero-GPU receipt changed between CPU booking and commit: {rel_s}"
                        )
            if isinstance(att_dir_rel, str) and att_dir_rel:
                att_dir_p = scoped(controller.repository, att_dir_rel)
                if att_dir_p.is_dir():
                    for cur_rp in sorted(att_dir_p.glob("*/reply.json")):
                        cur_rel = cur_rp.relative_to(controller.repository).as_posix()
                        if cur_rel not in files_s:
                            raise ValueError(
                                f"unexpected archived zero-GPU attempt receipt appeared before commit: {cur_rel}"
                            )
    archive_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in preserved:
        immutable(dst, src.read_bytes())
    if state_raw != next_raw:
        atomic(state_path, next_raw)
    if rks and hasattr(controller.bridge.host, "reconcile_zero_cost_archived_requests"):
        import inspect
        fn_rz = controller.bridge.host.reconcile_zero_cost_archived_requests
        rz_kwargs = {
            "allow_unknown_without_reply": allow_no_gpu,
            "require_known_rks": req_known_rks,
        }
        if "receipt_snapshot" in inspect.signature(fn_rz).parameters:
            rz_kwargs["receipt_snapshot"] = (receipt_snap if isinstance(receipt_snap, dict) else None)
            rz_kwargs["repo_root"] = controller.repository
        fn_rz(rks, tx.get("zero_reason") or "zero-cost archived via reopen", **rz_kwargs)
    for fname in (RESULT, "codex_result_delivery.json"):
        p = area / fname
        if p.is_file():
            p.unlink()
    handoff_p = area / HANDOFF
    if not handoff_p.is_file() or digest(handoff_p.read_bytes()) != tx["new_handoff_sha256"]:
        atomic(handoff_p, new_raw)
    tx_path.unlink(missing_ok=True)
    return True


def reopen_handoff(controller, topic, research, due, record, extra_evidence=None, *, close_unstarted_to_accept=False):
    """Reopen a local handoff closed with outcome='review' using a manager recovery/amendment record."""
    if utc_stamp(due) <= datetime.now(timezone.utc):
        raise ValueError("reopen-handoff deadline has expired")
    with controller.transaction(topic, shared=True) as (area, state):
        if (area / REOPEN_TX).exists():
            raise OriginUnavailable("the original reopen transaction must be recovered before reopening again")
        pack = state["pack"]
        session = os.environ.get("AUTO_RESEARCH_DIRECTION_SESSION") or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
        if (os.environ.get("AUTO_RESEARCH_MODE") != "explore"
                or os.environ.get("AUTO_RESEARCH_DIRECTION") != pack["direction"]
                or session != controller.direction_session(state)):
            raise ValueError("reopen-handoff requires the bound Antigravity direction in explore mode")
        controller.check_pack(pack, topic)
        controller.check_direction(state)
        if stopped(area, topic):
            raise ValueError("stopped topic cannot reopen local handoff")
        old_handoff_sha = state.get("local_handoff")
        handoff_path = area / HANDOFF
        result_path = area / RESULT
        if not old_handoff_sha or not handoff_path.is_file() or not result_path.is_file():
            raise ValueError("reopen-handoff requires a closed local handoff with codex_result.json")
        if handoff_path.resolve() != handoff_path or result_path.resolve() != result_path:
            raise ValueError("redirected local handoff or result file")
        old_handoff_raw = handoff_path.read_bytes()
        if digest(old_handoff_raw) != old_handoff_sha:
            raise ValueError("original local handoff changed")
        result_raw = result_path.read_bytes()
        result_obj = read_object(result_raw)
        result_sha = digest(result_raw)
        if result_obj.get("outcome") != "review":
            raise ValueError(f"reopen-handoff only allows outcome='review' (got {result_obj.get('outcome')!r})")
        registration = area / "registration.json"
        if registration.read_bytes() != encoded(pack):
            raise ValueError("original registration changed")

        queue = controller.bridge.state_path.parent
        active, manager = controller.bridge.lane(pack["direction"])
        if (not description(record, {"path", "sha256"})
                or not record["path"].startswith(f"general_recoveries/{topic}/")):
            raise ValueError("reopen-handoff requires a deployed manager recovery record under general_recoveries/<topic>/")
        approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
        issuer = approval.get("issued_by")
        if (approval.get("status") != "APPROVED"
                or issuer not in {manager, "controller", "idea-manager"}
                or not text(issuer) or issuer in {active, pack["owner"], state["executor"], state["hub"]}
                or approval.get("topic") != topic
                or approval.get("generation") != state["generation"]
                or approval.get("direction_session") != active
                or not text(approval.get("source")) or not text(approval.get("unavailable"))):
            raise ValueError("manager recovery record does not authorize reopening this local handoff")

        # Unified Bridge & GPU-queue reconciliation before mutating any state or archiving prior batch
        bstate = controller.bridge.state(required=bool(state["requests"]))
        by_rk = bstate.get("by_request_key") or {}
        jobs_map_reopen = bstate.get("jobs") or {}

        def _is_reconciled_harvest_rk(rk_id: str) -> bool:
            row = by_rk.get(rk_id)
            if not isinstance(row, dict) or row.get("status") != "done":
                return False
            mid = row.get("primary_mail")
            job = jobs_map_reopen.get(mid) if isinstance(mid, str) else None
            if not isinstance(job, dict) or job.get("status") != "done":
                return False
            actual_f = _safe_nonneg_float(row.get("actual_gpuh"))
            rh = row.get("reconciled_harvest")
            if actual_f is None or actual_f <= 0 or not isinstance(rh, dict) or "cpu_seconds" not in rh:
                return False
            cpu_f = _safe_nonneg_float(rh["cpu_seconds"])
            if cpu_f is None:
                return False
            return (
                rh.get("request") == rk_id
                and rh.get("mode") == "infrastructure"
                and rh.get("harvest_status") in HARVEST_INFRA_STATUSES
                and bool(rh.get("task_ids"))
            )

        def _is_reconciled_science_harvest_rk_reopen(rk_id: str) -> bool:
            row = by_rk.get(rk_id)
            if not isinstance(row, dict) or row.get("status") != "done":
                return False
            mid = row.get("primary_mail")
            job = jobs_map_reopen.get(mid) if isinstance(mid, str) else None
            if not isinstance(job, dict) or job.get("status") != "done":
                return False
            actual_f = _safe_nonneg_float(row.get("actual_gpuh"))
            rsh = row.get("reconciled_science_harvest")
            if actual_f is None or actual_f <= 0 or not isinstance(rsh, dict) or "cpu_seconds" not in rsh:
                return False
            cpu_f = _safe_nonneg_float(rsh["cpu_seconds"])
            if cpu_f is None:
                return False
            return rsh.get("mode") == "science" and rsh.get("request") == rk_id and bool(rsh.get("task_ids"))

        consumed_approval_shas = {
            r["approval"].get("sha256")
            for r in (state.get("local_reopens") or [])
            if isinstance(r, dict) and isinstance(r.get("approval"), dict) and r["approval"].get("sha256")
        }
        if record["sha256"] in consumed_approval_shas:
            raise ValueError("manager recovery approval record has already been consumed by an earlier reopen")
        if approval.get("result_sha256") is not None and approval.get("result_sha256") != result_sha:
            raise ValueError("manager approval result_sha256 does not match current codex_result.json")
        if approval.get("handoff_sha256") is not None and approval.get("handoff_sha256") != old_handoff_sha:
            raise ValueError("manager approval handoff_sha256 does not match active local_handoff")

        prior_plan_id = state.get("pending_plan")
        prior_accept_id = state.get("pending_acceptance")
        batch = state.get("batch")
        zse_verified = approval.get("zero_side_effect_verified") is True
        bound = False
        if prior_plan_id and prior_plan_id in state["requests"]:
            prior_rec = state["requests"][prior_plan_id]
            if (approval.get("request") == prior_plan_id
                    and approval.get("request_sha256") == prior_rec["request_sha256"]):
                bound = True
        if not bound and prior_accept_id and prior_accept_id in state["requests"]:
            acc_rec = state["requests"][prior_accept_id]
            if (approval.get("request") == prior_accept_id
                    and approval.get("request_sha256") == acc_rec["request_sha256"]):
                bound = True
        if not bound and batch:
            for slot in (batch.get("items") or {}).values():
                exec_id = slot.get("request")
                if (exec_id and exec_id in state["requests"]
                        and approval.get("request") == exec_id
                        and approval.get("request_sha256") == state["requests"][exec_id]["request_sha256"]
                        and (zse_verified or _is_reconciled_harvest_rk(exec_id) or _is_reconciled_science_harvest_rk_reopen(exec_id))):
                    bound = True
                    break
        if not bound and approval.get("result_sha256") == result_sha:
            bound = True
        if not bound:
            raise ValueError(
                "manager recovery record must bind the prior pending_plan/pending_acceptance request_sha256, "
                "a zero_side_effect_verified or harvest-reconciled execution request_sha256, or codex_result.json result_sha256"
            )

        running_rks = _active_topic_bridge_rks(by_rk, jobs_map_reopen, topic)
        if running_rks:
            raise ValueError(f"cannot reopen-handoff while Bridge requests are still running: {running_rks}")

        approval_has_amendment = False
        if approval.get("clear_protocol_amendment") is True:
            amendment = None
        elif "protocol_amendment" in approval and approval.get("protocol_amendment") is not None:
            amendment = approval.get("protocol_amendment")
            if not (text(amendment) or (isinstance(amendment, dict) and bool(amendment))):
                raise ValueError("protocol_amendment must be a non-empty string or object when provided")
            approval_has_amendment = True
        else:
            amendment = state.get("active_protocol_amendment")

        explicit_ap_route = (
            approval.get("close_unstarted_to_accept") is True
            or approval.get("route_to_acceptance") is True
        )
        requested_close_to_accept = bool(close_unstarted_to_accept) or explicit_ap_route
        close_batch_to_accept = False
        closed_ready_items: list[str] = []
        reconciled_harvest_rks: list[str] = []
        reconciled_science_harvest_rks: list[str] = []
        if requested_close_to_accept:
            if approval.get("result_sha256") != result_sha:
                raise ValueError(
                    "close-unstarted-to-accept requires manager approval bound to current codex_result.json result_sha256"
                )
            if not (explicit_ap_route or (bool(close_unstarted_to_accept) and approval_has_amendment)):
                raise ValueError(
                    "close-unstarted-to-accept requires manager approval with close_unstarted_to_accept=true/"
                    "route_to_acceptance=true or protocol_amendment bound to codex_result.json result_sha256"
                )
            if result_obj.get("handoff_sha256") != old_handoff_sha:
                raise ValueError("codex_result.json handoff_sha256 does not match active local_handoff")
            if batch is None:
                raise ValueError("close-unstarted-to-accept requires an active partial batch")
            if prior_plan_id is not None:
                raise ValueError("close-unstarted-to-accept cannot run while pending_plan is open")
            if prior_accept_id is not None:
                if result_obj.get("pending_acceptance") != prior_accept_id:
                    raise ValueError("close-unstarted-to-accept pending_acceptance does not match codex_result.json snapshot")
                prior_acc_row = by_rk.get(prior_accept_id) or {}
                prior_acc_status = prior_acc_row.get("status")
                prior_acc_mid = prior_acc_row.get("primary_mail")
                prior_acc_job = jobs_map_reopen.get(prior_acc_mid) if isinstance(prior_acc_mid, str) else None
                active_acc_statuses = {"running", "recovery_pending", "local_retry", "retry"}
                if (prior_acc_status in active_acc_statuses
                        or (isinstance(prior_acc_job, dict) and (
                            prior_acc_job.get("status") in active_acc_statuses
                            or prior_acc_job.get("pid") is not None
                            or prior_acc_job.get("worker_pid") is not None
                        ))):
                    raise ValueError(
                        f"cannot replace active pending_acceptance {prior_accept_id} in Bridge status {prior_acc_status!r}"
                    )
            res_batch = result_obj.get("batch")
            if (not isinstance(res_batch, dict)
                    or res_batch.get("event") != batch.get("event")
                    or set(res_batch.keys()) != set(batch.keys())
                    or any(res_batch[k] != batch[k] for k in res_batch if k != "items")):
                raise ValueError("close-unstarted-to-accept batch metadata diverges from codex_result.json snapshot")
            res_items = res_batch.get("items")
            cur_items = batch.get("items")
            if not (isinstance(res_items, dict) and isinstance(cur_items, dict) and set(res_items.keys()) == set(cur_items.keys())):
                raise ValueError("close-unstarted-to-accept batch items diverge from codex_result.json snapshot")
            prior_in_place_reopen = {
                str(r.get("previous_handoff_sha256") or "")
                for r in (state.get("local_reopens") or [])
                if isinstance(r, dict)
                and r.get("previous_handoff_sha256")
                and (
                    (isinstance(r.get("ops_recovery"), dict)
                     and r["ops_recovery"].get("mode") in {"in_place_batch", "science_harvest_accept", "accept_only"}
                     and r["ops_recovery"].get("batch_event") == batch.get("event"))
                    or (r.get("mode") == "close_unstarted_to_accept"
                        and r.get("batch_event") == batch.get("event"))
                )
            }
            for ik, cur_slot in cur_items.items():
                res_slot = res_items[ik]
                if not (isinstance(cur_slot, dict) and isinstance(res_slot, dict)):
                    raise ValueError(f"close-unstarted-to-accept malformed batch slot {ik}")
                if cur_slot == res_slot:
                    continue
                rk_s = cur_slot.get("request")
                s_rec = (state.get("requests") or {}).get(rk_s) if rk_s else None
                host_rk_s = by_rk.get(rk_s) if rk_s else None
                if cur_slot.get("harvest_reconciled") is True:
                    hr_m = s_rec.get("harvest_reconcile") if isinstance(s_rec, dict) else None
                    host_rh_s = host_rk_s.get("reconciled_harvest") if isinstance(host_rk_s, dict) else None
                    upgraded_inf = (
                        res_slot.get("status") == "not_run"
                        and res_slot.get("harvest_reconciled") is True
                        and isinstance(hr_m, dict) and isinstance(host_rh_s, dict)
                        and bool(hr_m.get("legacy_alias_upgrades"))
                        and hr_m.get("legacy_alias_upgrades") == host_rh_s.get("legacy_alias_upgrades")
                    )
                    allowed_h = ({old_handoff_sha} | prior_in_place_reopen) if upgraded_inf else {old_handoff_sha}
                    if not (isinstance(s_rec, dict) and s_rec.get("local_handoff") in allowed_h
                            and isinstance(hr_m, dict) and isinstance(host_rh_s, dict)
                            and res_slot.get("request") == rk_s
                            and (upgraded_inf or res_slot.get("status") == "started")
                            and cur_slot.get("status") == "not_run"):
                        raise ValueError(f"close-unstarted-to-accept batch slot {ik} diverges from codex_result.json snapshot")
                    hstat_s = hr_m.get("harvest_status")
                    tids_s = hr_m.get("task_ids")
                    expected_s = dict(res_slot)
                    expected_s.update(
                        status="not_run",
                        outcome=(hstat_s if hstat_s in {"completed", "not_run", "infrastructure"} else "infrastructure"),
                        cost={"gpu_hours": hr_m.get("actual_gpuh"), "cpu_seconds": hr_m.get("cpu_seconds")},
                        reason=f"Host harvest-reconciled actual-cost settlement ({hstat_s}, tasks={','.join(tids_s or [])})",
                        harvest_reconciled=True,
                        reconciled_harvest=host_rh_s,
                    )
                    if hr_m.get("budget_overrun"):
                        expected_s["budget_overrun"] = True
                    if cur_slot != expected_s:
                        raise ValueError(f"close-unstarted-to-accept settled infra slot {ik} diverges from codex_result.json snapshot")
                elif cur_slot.get("science_harvest_collected") is True:
                    sh_m = s_rec.get("science_harvest_collect") if isinstance(s_rec, dict) else None
                    host_rsh_s = host_rk_s.get("reconciled_science_harvest") if isinstance(host_rk_s, dict) else None
                    upgraded_sci = (
                        res_slot.get("status") == "reported"
                        and res_slot.get("science_harvest_collected") is True
                        and isinstance(sh_m, dict) and isinstance(host_rsh_s, dict)
                        and bool(sh_m.get("legacy_alias_upgrades"))
                        and sh_m.get("legacy_alias_upgrades") == host_rsh_s.get("legacy_alias_upgrades")
                    )
                    allowed_h = ({old_handoff_sha} | prior_in_place_reopen) if upgraded_sci else {old_handoff_sha}
                    rec_ptr_s = cur_slot.get("receipt")
                    if not (isinstance(s_rec, dict) and s_rec.get("local_handoff") in allowed_h
                            and isinstance(sh_m, dict) and isinstance(host_rsh_s, dict)
                            and res_slot.get("request") == rk_s
                            and (upgraded_sci or res_slot.get("status") == "started")
                            and cur_slot.get("status") == "reported"
                            and isinstance(rec_ptr_s, dict)
                            and rec_ptr_s.get("sha256") == sh_m.get("receipt_sha256")):
                        raise ValueError(f"close-unstarted-to-accept batch slot {ik} diverges from codex_result.json snapshot")
                    rec_obj_s = read_object(evidence(controller.repository, rec_ptr_s, [area]))
                    expected_cost_s = {"gpu_hours": sh_m.get("actual_gpuh"), "cpu_seconds": sh_m.get("cpu_seconds")}
                    if (rec_obj_s.get("request") != rk_s
                            or rec_obj_s.get("artifacts") != sh_m.get("artifacts")
                            or rec_obj_s.get("cost") != expected_cost_s):
                        raise ValueError(f"close-unstarted-to-accept science receipt for {ik} diverges from settled metadata")
                    expected_s = dict(res_slot)
                    expected_s.update(
                        status="reported",
                        outcome="completed",
                        artifacts=sh_m.get("artifacts"),
                        findings=sh_m.get("findings"),
                        receipt=rec_ptr_s,
                        cost=expected_cost_s,
                        science_harvest_collected=True,
                        reconciled_science_harvest=host_rsh_s,
                    )
                    if sh_m.get("budget_overrun"):
                        expected_s["budget_overrun"] = True
                    if cur_slot != expected_s:
                        raise ValueError(f"close-unstarted-to-accept settled science slot {ik} diverges from codex_result.json snapshot")
                else:
                    raise ValueError(f"close-unstarted-to-accept batch slot {ik} diverges from codex_result.json snapshot")

            unresolved = [k for k, s in cur_items.items() if s.get("status") not in {"reported", "not_run", "ready"}]
            if unresolved:
                raise ValueError(
                    f"close-unstarted-to-accept requires all executed items to be collected or harvest-reconciled first (unresolved: {unresolved})"
                )
            blocking_reported = [
                k for k, s in cur_items.items()
                if s.get("status") == "reported"
                and not (
                    s.get("outcome") in {"infrastructure", "not_run"}
                    and (s.get("cost") or {}).get("gpu_hours") == 0
                    and zse_verified
                )
            ]
            if not blocking_reported:
                raise ValueError(
                    "close-unstarted-to-accept requires at least one reported batch item; "
                    "use standard reopen-handoff for unstarted/failed batches"
                )
            for k_r, s_r in cur_items.items():
                if s_r.get("status") == "ready":
                    if s_r.get("request") is not None:
                        raise ValueError(f"ready batch slot {k_r} unexpectedly carries request {s_r.get('request')!r}")
                    closed_ready_items.append(k_r)
            closed_ready_items.sort()

            # Pre-validate research & extra_evidence now so post-accept auto-plan cannot fail on bad inputs.
            controller.validate_plan_inputs(state, research, extra_evidence=extra_evidence)

            already_booked_close = set(state.get("reconciled_harvest_rks") or [])
            checked_close_reqs: set[str] = set()
            for ik, slot in cur_items.items():
                s_stat = slot.get("status")
                req_id = slot.get("request")
                if s_stat == "ready":
                    continue
                if s_stat == "reported":
                    if not req_id or req_id not in state["requests"]:
                        raise ValueError(f"reported batch slot {ik} missing valid request record")
                    s_rec = state["requests"][req_id]
                    att_s = slot.get("attempt")
                    if not text(att_s):
                        raise ValueError(f"reported batch slot {ik} missing attempt id")
                    att_dir = (controller.repository / s_rec["request"]).parent / "attempts" / att_s
                    for art_ref in (slot.get("artifacts") or []):
                        evidence(controller.repository, art_ref, [scoped(controller.repository, slot["workdir"]), att_dir])
                    evidence(controller.repository, slot["receipt"], [area])
                if not req_id or req_id in checked_close_reqs:
                    continue
                checked_close_reqs.add(req_id)
                rk_row = by_rk.get(req_id)
                is_rh = _is_reconciled_harvest_rk(req_id)
                is_rsh = (not is_rh) and _is_reconciled_science_harvest_rk_reopen(req_id)
                slot_gpu = float((slot.get("contract") or {}).get("budget", {}).get("gpu_hours") or 0)
                if s_stat == "reported":
                    rep_gpu = _safe_nonneg_float((slot.get("cost") or {}).get("gpu_hours"))
                    if rep_gpu is None:
                        raise ValueError(f"reported batch slot {ik} has invalid cost.gpu_hours")
                    if slot.get("science_harvest_collected") is True:
                        if not is_rsh or req_id not in already_booked_close:
                            raise ValueError(f"science-harvest slot {ik} ({req_id}) is not settled on Bridge/controller")
                        rsh_m = (rk_row or {}).get("reconciled_science_harvest") or {}
                        add_g = _safe_nonneg_float((rk_row or {}).get("actual_gpuh"))
                        add_c = _safe_nonneg_float(rsh_m.get("cpu_seconds"))
                        if add_g is None or add_g <= 0.0 or add_c is None:
                            raise ValueError(f"science-harvest slot {ik} ({req_id}) has invalid Bridge cost")
                        _assert_booked_harvest_matches(
                            state, req_id, add_g, add_c, host_upgrades=rsh_m.get("legacy_alias_upgrades")
                        )
                        if slot.get("reconciled_science_harvest") != rsh_m:
                            raise ValueError(f"science-harvest slot {ik} ({req_id}) proof out of sync; run G sync-harvest-upgrade")
                        _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map_reopen, slot, req_id, science=True)
                        controller.bridge.ensure_gpu_available(
                            topic, req_id, required=True, allow_verified_science_harvest=True,
                        )
                    else:
                        if is_rh or is_rsh:
                            raise ValueError(f"reported batch slot {ik} ({req_id}) conflicts with harvest reconciliation state")
                        controller.bridge.ensure_gpu_available(
                            topic,
                            req_id,
                            required=(slot_gpu > 0 or rep_gpu > 0),
                            allow_verified_zero_cost_cancelled=(rep_gpu == 0.0),
                            accounted_gpu_hours=(rep_gpu if rep_gpu > 0.0 else None),
                        )
                elif s_stat == "not_run":
                    if slot.get("harvest_reconciled") is True:
                        if not is_rh or req_id not in already_booked_close:
                            raise ValueError(f"harvest-reconciled slot {ik} ({req_id}) is not settled on Bridge/controller")
                        rh_m = (rk_row or {}).get("reconciled_harvest") or {}
                        add_g = _safe_nonneg_float((rk_row or {}).get("actual_gpuh"))
                        add_c = _safe_nonneg_float(rh_m.get("cpu_seconds"))
                        if add_g is None or add_g <= 0.0 or add_c is None:
                            raise ValueError(f"harvest-reconciled slot {ik} ({req_id}) has invalid Bridge cost")
                        _assert_booked_harvest_matches(
                            state, req_id, add_g, add_c, host_upgrades=rh_m.get("legacy_alias_upgrades")
                        )
                        if slot.get("reconciled_harvest") != rh_m:
                            raise ValueError(f"harvest-reconciled slot {ik} ({req_id}) proof out of sync; run G sync-harvest-upgrade")
                        _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map_reopen, slot, req_id, science=False)
                        controller.bridge.ensure_gpu_available(
                            topic, req_id, required=True, allow_verified_reconciled_harvest=True,
                        )
                    else:
                        controller.bridge.ensure_gpu_available(
                            topic, req_id, required=(slot_gpu > 0), allow_verified_zero_cost_cancelled=True,
                        )
            close_batch_to_accept = True
        elif batch is not None:
            active_execs = [
                k for k, slot in (batch.get("items") or {}).items()
                if slot.get("status") in {"requested", "started"}
                and not (slot.get("request") and (
                    _is_reconciled_harvest_rk(slot.get("request"))
                    or _is_reconciled_science_harvest_rk_reopen(slot.get("request"))
                ))
            ]
            if active_execs and not zse_verified:
                raise ValueError(
                    "reopen-handoff with requested/started batch items requires zero_side_effect_verified=true "
                    "or host harvest-reconciled actual-cost settlement"
                )
            blocking_reported = [
                k for k, slot in (batch.get("items") or {}).items()
                if slot.get("status") == "reported"
                and not (
                    slot.get("outcome") in {"infrastructure", "not_run"}
                    and slot.get("cost", {}).get("gpu_hours") == 0
                    and zse_verified
                )
            ]
            if blocking_reported:
                raise ValueError(
                    f"cannot archive batch with already reported items before acceptance: {blocking_reported}"
                )
            checked_reqs: set[str] = set()
            for slot in (batch.get("items") or {}).values():
                req_id = slot.get("request")
                if slot.get("status") == "started" and not req_id:
                    raise ValueError("started batch slot missing request id; cannot archive safely")
                if not req_id or req_id in checked_reqs:
                    continue
                checked_reqs.add(req_id)
                rk_row = by_rk.get(req_id)
                is_rh = _is_reconciled_harvest_rk(req_id)
                is_rsh = (not is_rh) and _is_reconciled_science_harvest_rk_reopen(req_id)
                if is_rh:
                    reconciled_harvest_rks.append(req_id)
                    _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map_reopen, slot, req_id, science=False)
                elif is_rsh:
                    reconciled_science_harvest_rks.append(req_id)
                    _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map_reopen, slot, req_id, science=True)
                if slot.get("status") == "started" and not isinstance(rk_row, dict):
                    raise ValueError(
                        f"Bridge record missing for started execution request {req_id}; cannot verify zero side effect"
                    )
                if (rk_row or {}).get("status") == "reconcile_needed" and not zse_verified:
                    raise ValueError(f"cannot archive unreconciled execution request {req_id} without zero_side_effect_verified=true")
                slot_gpu = float((slot.get("contract") or {}).get("budget", {}).get("gpu_hours") or 0)
                controller.bridge.ensure_gpu_available(
                    topic,
                    req_id,
                    required=(slot_gpu > 0 or is_rh or is_rsh),
                    allow_verified_zero_cost_cancelled=zse_verified,
                    allow_verified_reconciled_harvest=is_rh,
                    allow_verified_science_harvest=is_rsh,
                )

        # Transactional preparation on a deep copy BEFORE moving/removing any original files (P0-2)
        next_state = copy.deepcopy(state)
        reopens = list(next_state.get("local_reopens") or [])
        reopen_idx = len(reopens) + 1
        archive_dir = area / "reopens" / f"r{reopen_idx:02d}_{old_handoff_sha[:8]}"

        if prior_plan_id and prior_plan_id in next_state["requests"]:
            next_state["requests"][prior_plan_id]["reopened_replaced"] = reopen_idx
        if prior_accept_id and prior_accept_id in next_state["requests"]:
            next_state["requests"][prior_accept_id]["reopened_replaced"] = reopen_idx
        next_state["pending_plan"] = None
        next_state["pending_acceptance"] = None
        next_state.pop("planning_terminal", None)
        if batch is not None and not close_batch_to_accept:
            archived_batches = list(next_state.get("reopened_batches") or [])
            batch_rec = {
                "reopen_index": reopen_idx,
                "after_history_len": len(next_state.get("history") or []),
                "batch": copy.deepcopy(batch),
                "record": record,
            }
            all_settled_rks = reconciled_harvest_rks + reconciled_science_harvest_rks
            if all_settled_rks:
                already_booked = set(next_state.get("reconciled_harvest_rks") or [])
                booked_tids = set(next_state.get("reconciled_harvest_tids") or [])
                spent = next_state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
                booked_details: dict[str, dict] = {}
                for rh_rk in all_settled_rks:
                    rk_row = by_rk.get(rh_rk) or {}
                    rh_meta = (
                        rk_row.get("reconciled_science_harvest")
                        if rh_rk in reconciled_science_harvest_rks
                        else rk_row.get("reconciled_harvest")
                    ) or {}
                    tids = [str(tid) for tid in (rh_meta.get("task_ids") or []) if str(tid)]
                    overlap = sorted(set(tids) & booked_tids)
                    if rh_rk not in already_booked and overlap:
                        raise ValueError(f"reconciled harvest task_ids already booked by another request: {overlap}")
                    add_gpu = _safe_nonneg_float(rk_row.get("actual_gpuh"))
                    if add_gpu is None or add_gpu <= 0.0 or "cpu_seconds" not in rh_meta:
                        raise ValueError(f"reconciled harvest for {rh_rk} missing explicit positive GPUh or cpu_seconds")
                    add_cpu = _safe_nonneg_float(rh_meta["cpu_seconds"])
                    if add_cpu is None:
                        raise ValueError(f"reconciled harvest for {rh_rk} has invalid cpu_seconds")
                    if rh_rk not in already_booked:
                        spent["gpu_hours"] = round(float(spent.get("gpu_hours") or 0.0) + add_gpu, 6)
                        spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + add_cpu, 6)
                        already_booked.add(rh_rk)
                        booked_tids.update(tids)
                    else:
                        _assert_booked_harvest_matches(
                            next_state, rh_rk, add_gpu, add_cpu, host_upgrades=rh_meta.get("legacy_alias_upgrades")
                        )
                    b_det = {
                        "actual_gpuh": add_gpu,
                        "cpu_seconds": add_cpu,
                        "task_ids": tids,
                        "harvest_status": rh_meta.get("harvest_status"),
                    }
                    if rh_meta.get("legacy_alias_upgrades"):
                        b_det["legacy_alias_upgrades"] = copy.deepcopy(rh_meta["legacy_alias_upgrades"])
                    booked_details[rh_rk] = b_det
                next_state["reconciled_harvest_rks"] = sorted(already_booked)
                next_state["reconciled_harvest_tids"] = sorted(booked_tids)
                batch_rec["reconciled_actual_costs"] = booked_details
            archived_batches.append(batch_rec)
            next_state["reopened_batches"] = archived_batches
            next_state["batch"] = None

        authority = {
            "schema_version": 1, "topic": topic, "direction": pack["direction"],
            "direction_session": session, "generation": next_state["generation"],
            "registration": pointer(controller.repository, registration),
            "authorization": pack["authorization"], "due": due, "research": research,
            "reopen_index": reopen_idx,
            "previous_handoff_sha256": old_handoff_sha,
            "previous_result_sha256": result_sha,
            "reopen_approval": record,
        }
        if extra_evidence:
            authority["extra_evidence"] = list(extra_evidence)
        if close_batch_to_accept:
            authority["mode"] = "close_unstarted_to_accept"
            authority["closed_ready_items"] = list(closed_ready_items)
        if amendment is not None:
            authority["protocol_amendment"] = amendment
            next_state["active_protocol_amendment"] = amendment
        else:
            next_state.pop("active_protocol_amendment", None)

        raw = encoded(authority)
        new_sha = digest(raw)
        next_state["local_handoff"] = new_sha
        reopen_entry = {
            "index": reopen_idx, "at": timestamp(),
            "previous_handoff_sha256": old_handoff_sha,
            "previous_result_sha256": result_sha,
            "new_handoff_sha256": new_sha,
            "approval": record,
            "archive_dir": archive_dir.relative_to(controller.repository).as_posix(),
        }
        if close_batch_to_accept:
            reopen_entry["mode"] = "close_unstarted_to_accept"
            reopen_entry["batch_event"] = batch["event"]
            reopen_entry["closed_ready_items"] = list(closed_ready_items)
        reopens.append(reopen_entry)
        next_state["local_reopens"] = reopens

        local = type(controller)(controller.root, repository=controller.repository, bridge=controller.bridge,
                                 ledger=controller.ledger, local=True)
        override_c = {"override_analyze_cap": True} if approval.get("override_analyze_cap", True) else None
        # Pre-compute archived zero-side-effect execution keys and preflight Bridge zero-cost eligibility BEFORE commit.
        # NEVER zero-reconcile any request already settled via host harvest actual-cost reconciliation.
        archived_zero_rks = []
        required_known_zero_rks = []
        archived_zero_receipt_snapshot: dict[str, dict[str, str | None]] = {}
        rh_set = set(reconciled_harvest_rks) | set(reconciled_science_harvest_rks)
        if batch is not None and not close_batch_to_accept and zse_verified:
            for slot in (batch.get("items") or {}).values():
                rid = slot.get("request")
                if not rid or rid in rh_set:
                    continue
                is_zero_slot = (
                    slot.get("status") in {"requested", "started"}
                    or (
                        slot.get("status") == "reported"
                        and slot.get("outcome") in {"infrastructure", "not_run"}
                        and slot.get("cost", {}).get("gpu_hours") == 0
                    )
                )
                if is_zero_slot and rid not in archived_zero_rks:
                    archived_zero_rks.append(rid)
                if slot.get("status") == "started" and rid not in required_known_zero_rks:
                    required_known_zero_rks.append(rid)
            if archived_zero_rks and hasattr(controller.bridge.host, "precheck_zero_cost_archived_requests"):
                controller.bridge.host.precheck_zero_cost_archived_requests(
                    archived_zero_rks, allow_unknown_without_reply=True,
                    require_known_rks=required_known_zero_rks,
                )
            if archived_zero_rks and next_state.get("reopened_batches"):
                archived_zero_receipt_snapshot = _book_archived_zero_gpu_cpu_seconds(
                    controller, next_state, next_state["reopened_batches"][-1], archived_zero_rks, batch
                )

        # Validate and build the next acceptance or plan BEFORE mutating/moving any prior files.
        if close_batch_to_accept:
            local.prepare_acceptance(area, next_state, due, close_unstarted=True, protocol_amendment=amendment)
        else:
            local.prepare_plan(
                area, next_state, topic, research, due,
                extra_evidence=extra_evidence,
                override_contract=override_c,
                protocol_amendment=amendment,
            )

        # Durable transactional commit journal: survive crash between state.json, archive, RESULT removal, HANDOFF swap, and host reconciliation.
        next_raw = encoded(next_state)
        delivery = area / "codex_result_delivery.json"
        tx_payload = {
            "schema_version": 2,
            "topic": topic,
            "reopen_index": reopen_idx,
            "archive_dir": archive_dir.relative_to(controller.repository).as_posix(),
            "new_handoff_sha256": new_sha,
            "new_handoff_b64": base64.b64encode(raw).decode("ascii"),
            "previous_state_sha256": digest((area / "state.json").read_bytes()),
            "next_state_sha256": digest(next_raw),
            "next_state_b64": base64.b64encode(next_raw).decode("ascii"),
            "previous_delivery_sha256": digest(delivery.read_bytes()) if delivery.is_file() else None,
            "archived_zero_rks": archived_zero_rks,
            "required_known_zero_rks": required_known_zero_rks,
            "archived_zero_receipt_snapshot": archived_zero_receipt_snapshot,
            "allow_unknown_without_reply": True,
            "zero_reason": f"zero-cost archived via {topic} reopen r{reopen_idx:02d} (zero_side_effect_verified=true)",
        }
        atomic(area / REOPEN_TX, encoded(tx_payload))
        try:
            _finalize_reopen_tx(controller, area)
        except ValueError:
            if (area / "state.json").read_bytes() != next_raw and (area / REOPEN_TX).is_file():
                (area / REOPEN_TX).unlink(missing_ok=True)
            raise
        state.clear()
        state.update(next_state)
        result_out = {
            "topic": topic, "reopen_index": reopen_idx,
            "handoff": pointer(controller.repository, area / HANDOFF),
            "request": state["pending_acceptance"] if close_batch_to_accept else state["pending_plan"],
            "due": due,
            "archived_to": archive_dir.relative_to(controller.repository).as_posix(),
        }
        if close_batch_to_accept:
            result_out["mode"] = "close_unstarted_to_accept"
            result_out["closed_ready_items"] = list(closed_ready_items)
        return result_out


def ops_recover(controller, topic, due, reason, *, zero_side_effect_verified=False):
    """Single-step monitor recovery for pure engineering-review blocks without waking direction or mutating protocol."""
    if utc_stamp(due) <= datetime.now(timezone.utc):
        raise ValueError("ops-recover deadline has expired")
    if not text(reason):
        raise ValueError("ops-recover requires a non-empty operational recovery reason")
    with controller.transaction(topic, shared=True) as (area, state):
        if (area / REOPEN_TX).exists():
            raise OriginUnavailable("the original reopen transaction must be recovered before ops-recover")
        pack = state["pack"]
        controller._require_monitor_caller(state, "ops-recover")

        controller.check_pack(pack, topic)
        controller.check_direction(state)
        if stopped(area, topic):
            raise ValueError("stopped topic cannot run ops-recover")
        if controller.strategy(topic)["triggers"]:
            raise ValueError("ops-recover cannot bypass active strategic red-light triggers")
        if state.get("planning_terminal"):
            raise ValueError("ops-recover cannot reopen a scientific planning_terminal review")

        old_handoff_sha = state.get("local_handoff")
        handoff_path = area / HANDOFF
        result_path = area / RESULT
        if not old_handoff_sha or not handoff_path.is_file() or not result_path.is_file():
            raise ValueError("ops-recover requires a closed local handoff with codex_result.json")
        if handoff_path.resolve() != handoff_path or result_path.resolve() != result_path:
            raise ValueError("redirected local handoff or result file")
        old_handoff_raw = handoff_path.read_bytes()
        if digest(old_handoff_raw) != old_handoff_sha:
            raise ValueError("original local handoff changed")
        old_handoff = read_object(old_handoff_raw)
        result_raw = result_path.read_bytes()
        result_obj = read_object(result_raw)
        result_sha = digest(result_raw)
        if result_obj.get("outcome") != "review":
            raise ValueError(f"ops-recover only allows outcome='review' (got {result_obj.get('outcome')!r})")

        prior_plan_id = state.get("pending_plan")
        prior_accept_id = state.get("pending_acceptance")
        batch = state.get("batch")
        bstate = controller.bridge.state(required=bool(state["requests"]))
        by_rk = bstate.get("by_request_key") or {}
        jobs_map = bstate.get("jobs") or {}

        def _batch_matches_result_snapshot(res_batch, cur_batch):
            if res_batch is None and cur_batch is None:
                return True
            if not (isinstance(res_batch, dict) and isinstance(cur_batch, dict)):
                return False
            if set(res_batch.keys()) != set(cur_batch.keys()):
                return False
            for k in res_batch:
                if k != "items" and res_batch[k] != cur_batch[k]:
                    return False
            res_items = res_batch.get("items")
            cur_items = cur_batch.get("items")
            if not (isinstance(res_items, dict) and isinstance(cur_items, dict)):
                return False
            if set(res_items.keys()) != set(cur_items.keys()):
                return False
            prior_in_place_handoffs = {
                str(r.get("previous_handoff_sha256") or "")
                for r in (state.get("local_reopens") or [])
                if isinstance(r, dict)
                and r.get("previous_handoff_sha256")
                and (
                    (isinstance(r.get("ops_recovery"), dict)
                     and r["ops_recovery"].get("mode") in {"in_place_batch", "science_harvest_accept", "accept_only"}
                     and r["ops_recovery"].get("batch_event") == cur_batch.get("event"))
                    or (r.get("mode") == "close_unstarted_to_accept"
                        and r.get("batch_event") == cur_batch.get("event"))
                )
            }
            for ik, cur_slot in cur_items.items():
                res_slot = res_items[ik]
                if not (isinstance(res_slot, dict) and isinstance(cur_slot, dict)):
                    if cur_slot != res_slot:
                        return False
                    continue
                if (cur_slot == res_slot
                        and cur_slot.get("harvest_reconciled") is not True
                        and cur_slot.get("science_harvest_collected") is not True):
                    continue
                if cur_slot.get("harvest_reconciled") is True:
                    rk_id = cur_slot.get("request")
                    s_rec = (state.get("requests") or {}).get(rk_id) if rk_id else None
                    hr_meta = s_rec.get("harvest_reconcile") if isinstance(s_rec, dict) else None
                    host_rk = by_rk.get(rk_id) if rk_id else None
                    host_rh = host_rk.get("reconciled_harvest") if isinstance(host_rk, dict) else None
                    is_upgraded_infra = (
                        res_slot.get("status") == "not_run"
                        and res_slot.get("harvest_reconciled") is True
                        and isinstance(hr_meta, dict)
                        and isinstance(host_rh, dict)
                        and bool(hr_meta.get("legacy_alias_upgrades"))
                        and hr_meta.get("legacy_alias_upgrades") == host_rh.get("legacy_alias_upgrades")
                    )
                    allowed_handoffs = (
                        ({old_handoff_sha} | prior_in_place_handoffs)
                        if (cur_slot == res_slot or is_upgraded_infra)
                        else {old_handoff_sha}
                    )
                    if not (isinstance(s_rec, dict) and s_rec.get("local_handoff") in allowed_handoffs
                            and isinstance(hr_meta, dict) and isinstance(host_rh, dict)):
                        return False
                    hstat = hr_meta.get("harvest_status")
                    tids = hr_meta.get("task_ids")
                    host_cpu = _safe_nonneg_float(host_rh.get("cpu_seconds"))
                    host_gpu = _safe_nonneg_float(host_rk.get("actual_gpuh"))
                    if (not isinstance(tids, list)
                            or host_rh.get("request") != rk_id
                            or host_rh.get("harvest_status") != hstat
                            or host_rh.get("task_ids") != tids
                            or host_gpu is None or round(host_gpu, 6) != hr_meta.get("actual_gpuh")
                            or host_cpu is None or round(host_cpu, 6) != hr_meta.get("cpu_seconds")
                            or host_rh.get("harvest_sha256") != hr_meta.get("harvest_sha256")
                            or cur_slot.get("reconciled_harvest") != host_rh):
                        return False
                    if cur_slot == res_slot:
                        continue
                    if not is_upgraded_infra and (res_slot.get("status") != "started" or cur_slot.get("status") != "not_run"):
                        return False
                    if cur_slot.get("status") != "not_run" or res_slot.get("request") != rk_id:
                        return False
                    settled_outcome = hstat if hstat in {"completed", "not_run", "infrastructure"} else "infrastructure"
                    expected = dict(res_slot)
                    expected.update(
                        status="not_run",
                        outcome=settled_outcome,
                        cost={"gpu_hours": hr_meta.get("actual_gpuh"), "cpu_seconds": hr_meta.get("cpu_seconds")},
                        reason=f"Host harvest-reconciled actual-cost settlement ({hstat}, tasks={','.join(tids)})",
                        harvest_reconciled=True,
                        reconciled_harvest=host_rh,
                    )
                    if hr_meta.get("budget_overrun"):
                        expected["budget_overrun"] = True
                    if cur_slot != expected:
                        return False
                elif cur_slot.get("science_harvest_collected") is True:
                    rk_id = cur_slot.get("request")
                    s_rec = (state.get("requests") or {}).get(rk_id) if rk_id else None
                    sh_meta = s_rec.get("science_harvest_collect") if isinstance(s_rec, dict) else None
                    host_rk = by_rk.get(rk_id) if rk_id else None
                    host_rsh = host_rk.get("reconciled_science_harvest") if isinstance(host_rk, dict) else None
                    is_upgraded_sci = (
                        res_slot.get("status") == "reported"
                        and res_slot.get("science_harvest_collected") is True
                        and isinstance(sh_meta, dict)
                        and isinstance(host_rsh, dict)
                        and bool(sh_meta.get("legacy_alias_upgrades"))
                        and sh_meta.get("legacy_alias_upgrades") == host_rsh.get("legacy_alias_upgrades")
                    )
                    allowed_handoffs = (
                        ({old_handoff_sha} | prior_in_place_handoffs)
                        if (cur_slot == res_slot or is_upgraded_sci)
                        else {old_handoff_sha}
                    )
                    if not (isinstance(s_rec, dict) and s_rec.get("local_handoff") in allowed_handoffs
                            and isinstance(sh_meta, dict) and isinstance(host_rsh, dict)):
                        return False
                    hstat = sh_meta.get("harvest_status")
                    tids = sh_meta.get("task_ids")
                    host_cpu = _safe_nonneg_float(host_rsh.get("cpu_seconds"))
                    host_gpu = _safe_nonneg_float(host_rk.get("actual_gpuh"))
                    rsh_gpu = _safe_nonneg_float(host_rsh.get("actual_gpuh"))
                    rec_ptr = cur_slot.get("receipt")
                    if (not isinstance(tids, list)
                            or host_rsh.get("mode") != "science"
                            or host_rsh.get("request") != rk_id
                            or host_rsh.get("harvest_status") != hstat
                            or host_rsh.get("task_ids") != tids
                            or host_gpu is None or round(host_gpu, 6) != sh_meta.get("actual_gpuh")
                            or rsh_gpu is None or round(rsh_gpu, 6) != sh_meta.get("actual_gpuh")
                            or host_cpu is None or round(host_cpu, 6) != sh_meta.get("cpu_seconds")
                            or host_rsh.get("harvest_sha256") != sh_meta.get("harvest_sha256")
                            or cur_slot.get("reconciled_science_harvest") != host_rsh
                            or not isinstance(rec_ptr, dict)
                            or rec_ptr.get("sha256") != sh_meta.get("receipt_sha256")):
                        return False
                    try:
                        rec_obj = read_object(evidence(controller.repository, rec_ptr, [area]))
                    except (OSError, ValueError):
                        return False
                    expected_cost = {"gpu_hours": sh_meta.get("actual_gpuh"), "cpu_seconds": sh_meta.get("cpu_seconds")}
                    if (rec_obj.get("request") != rk_id
                            or rec_obj.get("artifacts") != sh_meta.get("artifacts")
                            or rec_obj.get("cost") != expected_cost):
                        return False
                    if cur_slot == res_slot:
                        continue
                    if not is_upgraded_sci and (res_slot.get("status") != "started" or cur_slot.get("status") != "reported"):
                        return False
                    if cur_slot.get("status") != "reported" or res_slot.get("request") != rk_id:
                        return False
                    expected = dict(res_slot)
                    expected.update(
                        status="reported",
                        outcome="completed",
                        artifacts=sh_meta.get("artifacts"),
                        findings=sh_meta.get("findings"),
                        receipt=rec_ptr,
                        cost=expected_cost,
                        science_harvest_collected=True,
                        reconciled_science_harvest=host_rsh,
                    )
                    if sh_meta.get("budget_overrun"):
                        expected["budget_overrun"] = True
                    if cur_slot != expected:
                        return False
                else:
                    return False
            return True

        if (result_obj.get("topic") != topic
                or result_obj.get("handoff_sha256") != old_handoff_sha
                or result_obj.get("pending_plan") != prior_plan_id
                or result_obj.get("pending_acceptance") != prior_accept_id
                or not _batch_matches_result_snapshot(result_obj.get("batch"), batch)
                or not text(result_obj.get("finished_at"))):
            raise ValueError("codex_result.json does not match the current closed local handoff and pending state")

        def _is_reconciled_harvest_rk(rk_id: str) -> bool:
            row = by_rk.get(rk_id)
            if not isinstance(row, dict) or row.get("status") != "done":
                return False
            mid = row.get("primary_mail")
            job = jobs_map.get(mid) if isinstance(mid, str) else None
            if not isinstance(job, dict) or job.get("status") != "done":
                return False
            actual = row.get("actual_gpuh")
            rh = row.get("reconciled_harvest")
            if not (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                    and math.isfinite(float(actual)) and float(actual) > 0):
                return False
            if not isinstance(rh, dict) or "cpu_seconds" not in rh:
                return False
            cpu = _safe_nonneg_float(rh["cpu_seconds"])
            if cpu is None:
                return False
            return (
                rh.get("request") == rk_id
                and rh.get("mode") == "infrastructure"
                and rh.get("harvest_status") in HARVEST_INFRA_STATUSES
                and bool(rh.get("task_ids"))
            )

        def _is_bound_eng_rk(rk_id: str, *, expected_attempt: str | None = None) -> bool:
            rec = state["requests"].get(rk_id)
            row = by_rk.get(rk_id)
            if not isinstance(rec, dict) or not isinstance(row, dict):
                return False
            contract = rec.get("contract") or {}
            att = row.get("attempt_id")
            if (not isinstance(att, str) or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", att)
                    or (expected_attempt is not None and att != expected_attempt)):
                return False
            if (row.get("topic") != topic
                    or row.get("local_handoff") != old_handoff_sha
                    or row.get("evidence_digest") != contract.get("evidence_digest")):
                return False
            mid = row.get("primary_mail")
            job = jobs_map.get(mid) if isinstance(mid, str) else None
            if (mid != "local-" + rk_id or not isinstance(job, dict)
                    or job.get("attempt_id") != att
                    or job.get("local_handoff") != old_handoff_sha
                    or job.get("contract") != contract):
                return False
            if row.get("status") == "reconcile_needed" and job.get("status") == "reconcile_needed":
                return True
            return _is_reconciled_harvest_rk(rk_id) and job.get("status") == "done"

        def _is_bound_science_harvest_rk(rk_id: str, *, expected_attempt: str | None = None) -> bool:
            rec = state["requests"].get(rk_id)
            row = by_rk.get(rk_id)
            if not isinstance(rec, dict) or not isinstance(row, dict):
                return False
            if rec.get("local_handoff") != old_handoff_sha:
                return False
            att = row.get("attempt_id")
            contract = rec.get("contract")
            if (row.get("topic") != topic
                    or row.get("local_handoff") != old_handoff_sha
                    or row.get("evidence_digest") != rec.get("evidence_digest")
                    or not text(att)
                    or (expected_attempt is not None and att != expected_attempt)):
                return False
            mid = row.get("primary_mail")
            job = jobs_map.get(mid) if isinstance(mid, str) else None
            if (mid != "local-" + rk_id or not isinstance(job, dict)
                    or job.get("attempt_id") != att
                    or job.get("local_handoff") != old_handoff_sha
                    or job.get("contract") != contract
                    or row.get("status") != "done"
                    or job.get("status") != "done"):
                return False
            rsh = row.get("reconciled_science_harvest")
            actual_f = _safe_nonneg_float(row.get("actual_gpuh"))
            if not (isinstance(rsh, dict) and rsh.get("mode") == "science" and rsh.get("request") == rk_id
                    and bool(rsh.get("task_ids"))
                    and actual_f is not None and actual_f > 0):
                return False
            return True

        review_kind = result_obj.get("review_kind")
        if review_kind == REVIEW_KIND_SCIENTIFIC:
            raise ValueError("ops-recover cannot reopen review_kind='scientific'; route to direction for scientific review")

        # Always require concrete, generation-bound evidence of an active reconcile_needed/harvest request.
        result_reason = str(result_obj.get("reason") or "")
        pending_pairs: list[tuple[str, str | None]] = [(rk, None) for rk in (prior_plan_id, prior_accept_id) if rk]
        settled_in_place_pairs: list[tuple[str, str | None]] = []
        science_collected_pairs: list[tuple[str, str | None]] = []
        if batch:
            for slot in (batch.get("items") or {}).values():
                if slot.get("status") == "started" and not slot.get("request"):
                    raise ValueError("started batch slot missing request id; cannot run ops-recover")
                if slot.get("request") and slot.get("status") in {"requested", "started"}:
                    pending_pairs.append((slot["request"], slot.get("attempt") if slot.get("status") == "started" else None))
                elif (slot.get("request") and slot.get("status") == "not_run"
                      and slot.get("harvest_reconciled") is True
                      and not slot.get("budget_overrun")):
                    s_rk = slot["request"]
                    s_rec = state["requests"].get(s_rk) or {}
                    hr_meta = s_rec.get("harvest_reconcile")
                    if (s_rec.get("local_handoff") == old_handoff_sha
                            and isinstance(hr_meta, dict)
                            and not hr_meta.get("budget_overrun")
                            and text(slot.get("attempt"))
                            and result_reason.startswith(f"{s_rk}:")):
                        settled_in_place_pairs.append((s_rk, slot.get("attempt")))
                elif (slot.get("request") and slot.get("status") == "reported"
                      and slot.get("outcome") == "completed"
                      and slot.get("science_harvest_collected") is True
                      and not slot.get("budget_overrun")):
                    s_rk = slot["request"]
                    s_rec = state["requests"].get(s_rk) or {}
                    sh_meta = s_rec.get("science_harvest_collect")
                    if (s_rec.get("local_handoff") == old_handoff_sha
                            and isinstance(sh_meta, dict)
                            and not sh_meta.get("budget_overrun")
                            and text(slot.get("attempt"))
                            and result_reason.startswith(f"{s_rk}:")):
                        science_collected_pairs.append((s_rk, slot.get("attempt")))
        has_eng_rk = any(_is_bound_eng_rk(rk, expected_attempt=att) for rk, att in pending_pairs)
        has_settled_in_place_eng = (
            review_kind == REVIEW_KIND_ENGINEERING
            and bool(settled_in_place_pairs)
            and any(_is_bound_eng_rk(rk, expected_attempt=att) for rk, att in settled_in_place_pairs)
        )
        has_science_collected = (
            review_kind == REVIEW_KIND_ENGINEERING
            and bool(science_collected_pairs)
            and any(_is_bound_science_harvest_rk(rk, expected_attempt=att) for rk, att in science_collected_pairs)
        )
        has_history_queue_reconcile = False
        if (not has_eng_rk and not has_settled_in_place_eng and not has_science_collected
                and review_kind == REVIEW_KIND_ENGINEERING
                and batch is None and prior_plan_id is None and prior_accept_id is None
                and bool(state.get("history"))):
            last_hist = state["history"][-1]
            last_cont = last_hist.get("continuation") or {}
            hist_rks = {
                slot.get("request") for slot in (last_hist.get("items") or {}).values()
                if isinstance(slot, dict) and slot.get("request")
            }
            m_disp = _DISPUTED_QUEUE_RE.match(result_reason)
            if (m_disp and m_disp.group(1) in hist_rks
                    and last_cont.get("decision") == "continue"
                    and not _batch_has_verified_science(last_hist, controller=controller, area=area)):
                raw_tids = m_disp.group(2)
                reason_rk = m_disp.group(1)
                if raw_tids != "NONE":
                    expected_entries: list[tuple[str, str]] = []
                    for tok in (t for t in raw_tids.split(",") if t):
                        if tok.count("@") > 1:
                            raise ValueError(
                                f"ops-recover history queue reconciliation refused: ambiguous disputed token {tok!r}"
                            )
                        if "@" in tok:
                            tid_p, orig_bind = tok.split("@", 1)
                        else:
                            tid_p, orig_bind = tok, reason_rk
                        if (not _DISPUTED_TOKEN_PART_RE.fullmatch(tid_p)
                                or not _DISPUTED_TOKEN_PART_RE.fullmatch(orig_bind)
                                or orig_bind == "CONFLICT"):
                            raise ValueError(
                                f"ops-recover history queue reconciliation refused: malformed or conflicting disputed token {tok!r}"
                            )
                        expected_entries.append((tid_p, orig_bind))
                    if not expected_entries:
                        raise ValueError(
                            f"ops-recover history queue reconciliation refused: empty disputed task list {raw_tids!r}"
                        )
                    qpath = controller.bridge.state_path.parent / "gpu_tasks.json"
                    if not qpath.is_file():
                        raise ValueError("ops-recover history queue reconciliation failed: gpu_tasks.json is missing")
                    qobj = read_object(qpath.read_bytes())
                    qtasks = qobj.get("tasks") if isinstance(qobj, dict) else None
                    if not isinstance(qtasks, list) or not all(isinstance(r, dict) for r in qtasks):
                        raise ValueError("ops-recover history queue reconciliation failed: gpu_tasks.json is malformed")
                    rows_by_tid: dict[str, list[dict]] = {}
                    for r in qtasks:
                        raw_rtid = r.get("id")
                        if isinstance(raw_rtid, str) and raw_rtid and raw_rtid == raw_rtid.strip():
                            rows_by_tid.setdefault(raw_rtid, []).append(r)
                    missing_tids = sorted({tid_p for tid_p, _ in expected_entries} - set(rows_by_tid))
                    if missing_tids:
                        raise ValueError(
                            f"ops-recover history queue reconciliation refused: disputed GPU task(s) "
                            f"{missing_tids} vanished from gpu_tasks.json without affirmative settlement"
                        )
                    # Prevent disputed-task laundering (e.g. hollow {"id":"T1"} or rebinding T1@rk_1 to a foreign/prior request)
                    # while verifying objective cost settlement on topic-level (T4@TOPIC) and historical (T3@rk_0) tasks.
                    known_rks_ops = set(by_rk) | set(state["requests"])
                    prior_rks_to_verify: set[str] = set()
                    for tid, orig_bind in expected_entries:
                        trows = rows_by_tid[tid]
                        if len(trows) != 1:
                            raise ValueError(
                                f"ops-recover history queue reconciliation refused: duplicate disputed task_id {tid}"
                            )
                        trow = trows[0]
                        raw_av = trow.get("argv_task")
                        cg_t = trow.get("codex_general")
                        if orig_bind == "CONFLICT" or (cg_t is not None and not isinstance(cg_t, dict)):
                            bound_ok = False
                        elif orig_bind == "TOPIC":
                            raw_cgr = cg_t.get("request") if isinstance(cg_t, dict) else None
                            av_ok_topic = (
                                raw_av in (None, "")
                                or (
                                    isinstance(raw_av, str)
                                    and raw_av == raw_av.strip()
                                    and raw_av not in known_rks_ops
                                    and not _STD_BRIDGE_RK_RE.fullmatch(raw_av)
                                )
                            )
                            note_has_any_rk = (
                                any(queue_row_belongs_to(trow, krk, known_requests=known_rks_ops) for krk in known_rks_ops)
                                or _note_is_ambiguous_for_request(trow.get("note"), "", known_rks_ops)
                            )
                            bound_ok = (
                                trow.get("topic") == topic
                                and raw_cgr in (None, "")
                                and av_ok_topic
                                and not note_has_any_rk
                                and _argv_task_flag_matches(trow, raw_av or "", "")
                            )
                        else:
                            raw_cgr = cg_t.get("request") if isinstance(cg_t, dict) else None
                            if raw_cgr is not None and (not isinstance(raw_cgr, str) or raw_cgr != raw_cgr.strip()):
                                bound_ok = False
                            elif raw_av is not None and (not isinstance(raw_av, str) or raw_av != raw_av.strip()):
                                bound_ok = False
                            elif raw_cgr is not None and raw_cgr != "" and raw_cgr != orig_bind:
                                bound_ok = False
                            elif not _argv_task_flag_matches(trow, raw_av or "", raw_cgr or ""):
                                bound_ok = False
                            elif raw_av is not None and raw_av != "" and raw_av != orig_bind:
                                is_custom_slug = (
                                    isinstance(raw_av, str)
                                    and raw_av == raw_av.strip()
                                    and raw_cgr in (None, "")
                                    and raw_av not in known_rks_ops
                                    and not _STD_BRIDGE_RK_RE.fullmatch(raw_av)
                                )
                                bound_ok = (
                                    is_custom_slug
                                    and queue_row_belongs_to(trow, orig_bind, known_requests=known_rks_ops)
                                    and not _note_is_ambiguous_for_request(trow.get("note"), orig_bind, known_rks_ops)
                                )
                            else:
                                bound_ok = (
                                    (raw_av == orig_bind)
                                    or (raw_cgr == orig_bind)
                                    or (
                                        raw_cgr in (None, "")
                                        and queue_row_belongs_to(trow, orig_bind, known_requests=known_rks_ops)
                                        and not _note_is_ambiguous_for_request(trow.get("note"), orig_bind, known_rks_ops)
                                    )
                                )
                        if (not bound_ok
                                or trow.get("status") not in {"done", "failed", "cancelled"}
                                or trow.get("reconcile_needed") is True):
                            raise ValueError(
                                f"ops-recover history queue reconciliation refused: disputed GPU task {tid} "
                                f"is unbound, rebound, or not affirmatively settled for {orig_bind}"
                            )
                        if orig_bind == "TOPIC":
                            if not controller.bridge._row_is_verified_zero_cost_cancelled(trow):
                                raise ValueError(
                                    f"ops-recover history queue reconciliation refused: topic-level disputed GPU task {tid} "
                                    f"lacks verified zero-cost cancellation proof"
                                )
                        elif orig_bind not in hist_rks:
                            if orig_bind not in state["requests"]:
                                raise ValueError(
                                    f"ops-recover history queue reconciliation refused: historical disputed task {tid} "
                                    f"references unknown request {orig_bind}"
                                )
                            prior_rks_to_verify.add(orig_bind)
                    qtasks_snap = qtasks
                    for prior_rk in sorted(prior_rks_to_verify):
                        prior_gpu = _accounted_gpuh_for_historical_request(state, prior_rk)
                        try:
                            controller.bridge.ensure_gpu_available(
                                topic,
                                prior_rk,
                                required=False,
                                allow_verified_zero_cost_cancelled=(prior_gpu == 0.0),
                                accounted_gpu_hours=(prior_gpu if prior_gpu > 0.0 else None),
                                tasks_snapshot=qtasks_snap,
                                known_requests=known_rks_ops,
                            )
                        except ValueError as exc:
                            raise ValueError(
                                f"ops-recover history queue reconciliation refused for prior request {prior_rk}: {exc}"
                            ) from exc
                else:
                    qtasks_snap = None
                try:
                    has_history_queue_reconcile = bool(
                        can_retry_engineering(controller, state, tasks_snapshot=qtasks_snap)
                    )
                except ResourceCostMismatch as exc:
                    raise ValueError(
                        f"ops-recover history queue reconciliation still failing: {exc}"
                    ) from exc
        if not has_eng_rk and not has_settled_in_place_eng and not has_science_collected and not has_history_queue_reconcile:
            raise ValueError("ops-recover requires an active generation-bound reconcile_needed or harvest-reconciled engineering request")

        registration = area / "registration.json"
        if registration.read_bytes() != encoded(pack):
            raise ValueError("original registration changed")

        running_rks = _active_topic_bridge_rks(by_rk, jobs_map, topic)
        if running_rks:
            raise ValueError(f"cannot ops-recover while Bridge requests are still running: {running_rks}")

        # Case A: readonly pending_acceptance failed on an already-reported batch (may hold completed scientific data!).
        # Preserve the batch intact and re-arm acceptance directly instead of discarding reported work.
        accept_only_recovery = (
            prior_accept_id is not None
            and batch is not None
            and not any(slot.get("status") in {"requested", "started"} for slot in (batch.get("items") or {}).values())
            and _is_bound_eng_rk(prior_accept_id)
            and (by_rk.get(prior_accept_id) or {}).get("status") == "reconcile_needed"
        )

        # P0-1/P1-4 universal guard: ANY batch carrying partial crash artifacts (top-level or task-level, on slot or Bridge)
        # MUST escalate to scientific review across ALL ops-recover modes UNLESS a manager already adjudicated this exact
        # batch via `reopen-handoff --close-unstarted-to-accept` and ops-recover is only retrying read-only acceptance.
        manager_adjudicated_partial_accept = (
            accept_only_recovery
            and any(
                isinstance(r, dict)
                and r.get("mode") == "close_unstarted_to_accept"
                and r.get("batch_event") == batch.get("event")
                and isinstance(r.get("approval"), dict)
                for r in (state.get("local_reopens") or [])
            )
        )

        def _proof_has_partial_artifacts(proof_obj) -> bool:
            if not isinstance(proof_obj, dict):
                return False
            if proof_obj.get("contains_partial_artifacts") is True or bool(proof_obj.get("partial_artifact_keys")):
                return True
            return any(
                isinstance(tp, dict)
                and (tp.get("contains_partial_artifacts") is True or bool(tp.get("partial_artifact_keys")))
                for tp in (proof_obj.get("tasks") or [])
            )

        if batch is not None and not manager_adjudicated_partial_accept:
            for _sname, _sl in (batch.get("items") or {}).items():
                _s_rk = _sl.get("request")
                _br_row = by_rk.get(_s_rk) if _s_rk else None
                _br_mid = _br_row.get("primary_mail") if isinstance(_br_row, dict) else None
                _br_job = jobs_map.get(_br_mid) if isinstance(_br_mid, str) else None
                _pa_objs = (
                    _sl,
                    _sl.get("reconciled_harvest"),
                    _sl.get("reconciled_science_harvest"),
                    _br_row,
                    (_br_row.get("reconciled_harvest") if isinstance(_br_row, dict) else None),
                    (_br_row.get("reconciled_science_harvest") if isinstance(_br_row, dict) else None),
                    _br_job,
                    (_br_job.get("reconciled_harvest") if isinstance(_br_job, dict) else None),
                    (_br_job.get("reconciled_science_harvest") if isinstance(_br_job, dict) else None),
                )
                if any(_proof_has_partial_artifacts(_pa_o) for _pa_o in _pa_objs):
                    raise ValueError(
                        f"ops-recover cannot auto-recover batch item {_sname} with partial crash artifacts; "
                        "escalate to scientific review"
                    )

        # Case B: a batch holding completed scientific item(s) had another slot interrupted & settled in-place via
        # `G reconcile --harvest-reconciled` without budget overrun. Preserve the batch intact (max 1 in-place recovery
        # per batch event, still bounded by MAX_CONSECUTIVE_ENG_RETRIES), clear the engineering review result, and
        # resume remaining ready items (or advance directly to acceptance).
        in_place_batch_recovery = (
            not accept_only_recovery
            and prior_plan_id is None
            and prior_accept_id is None
            and batch is not None
            and has_settled_in_place_eng
            and not any(slot.get("budget_overrun") for slot in (batch.get("items") or {}).values())
            and not any(slot.get("status") in {"requested", "started"} for slot in (batch.get("items") or {}).values())
            and any(
                slot.get("status") == "reported" and slot.get("outcome") == "completed"
                for slot in (batch.get("items") or {}).values()
            )
        )
        if in_place_batch_recovery:
            if stopped(area, topic):
                raise ValueError("cannot run in-place ops-recover on a stopped/held topic; adjudicate manually")
            prior_in_place = sum(
                1 for r in (state.get("local_reopens") or [])
                if isinstance(r, dict)
                and isinstance(r.get("ops_recovery"), dict)
                and r["ops_recovery"].get("mode") == "in_place_batch"
                and r["ops_recovery"].get("batch_event") == batch.get("event")
            )
            if prior_in_place >= 1:
                raise ValueError(
                    f"in-place batch ops-recover already used once for batch {batch.get('event')}; "
                    "escalate to scientific review"
                )
            streak_batches, _ = _trailing_engineering_streak(state, controller=controller, area=area)
            if (streak_batches + 1) >= MAX_CONSECUTIVE_ENG_RETRIES:
                raise ValueError(
                    f"ops-recover in-place batch exceeds consecutive engineering circuit-breaker "
                    f"(batches={streak_batches + 1}/{MAX_CONSECUTIVE_ENG_RETRIES}); escalate to scientific review"
                )
        # Case C: an interrupted execution finished cleanly on remote GPU (done/rc=0) and was collected in-place via
        # `G collect-harvest`. Preserve the completed scientific batch intact and route directly to independent
        # read-only acceptance (or continue remaining ready arms within budget).
        science_harvest_accept_recovery = (
            not accept_only_recovery
            and not in_place_batch_recovery
            and prior_plan_id is None
            and prior_accept_id is None
            and batch is not None
            and has_science_collected
            and not any(slot.get("budget_overrun") for slot in (batch.get("items") or {}).values())
            and not any(slot.get("status") in {"requested", "started"} for slot in (batch.get("items") or {}).values())
            and any(
                slot.get("status") == "reported" and slot.get("outcome") == "completed"
                for slot in (batch.get("items") or {}).values()
            )
        )
        if science_harvest_accept_recovery:
            if stopped(area, topic):
                raise ValueError("cannot run science-harvest ops-recover on a stopped/held topic; adjudicate manually")
            prior_sh = sum(
                1 for r in (state.get("local_reopens") or [])
                if isinstance(r, dict)
                and isinstance(r.get("ops_recovery"), dict)
                and r["ops_recovery"].get("mode") == "science_harvest_accept"
                and r["ops_recovery"].get("batch_event") == batch.get("event")
            )
            if prior_sh >= 1:
                raise ValueError(
                    f"science-harvest ops-recover already used once for batch {batch.get('event')}; "
                    "escalate to scientific review"
                )
        preserve_batch = accept_only_recovery or in_place_batch_recovery or science_harvest_accept_recovery

        if batch is not None and preserve_batch:
            def _is_reconciled_science_harvest_rk_ops(rk_id: str) -> bool:
                row = by_rk.get(rk_id)
                if not isinstance(row, dict) or row.get("status") != "done":
                    return False
                mid = row.get("primary_mail")
                job = jobs_map.get(mid) if isinstance(mid, str) else None
                if not isinstance(job, dict) or job.get("status") != "done":
                    return False
                actual_f = _safe_nonneg_float(row.get("actual_gpuh"))
                rsh = row.get("reconciled_science_harvest")
                if actual_f is None or actual_f <= 0 or not isinstance(rsh, dict) or "cpu_seconds" not in rsh:
                    return False
                cpu_f = _safe_nonneg_float(rsh["cpu_seconds"])
                if cpu_f is None:
                    return False
                return rsh.get("mode") == "science" and rsh.get("request") == rk_id and bool(rsh.get("task_ids"))

            already_booked_preserve = set(state.get("reconciled_harvest_rks") or [])
            checked_preserve: set[str] = set()
            for ik_p, slot in (batch.get("items") or {}).items():
                req_id = slot.get("request")
                if not req_id or req_id in checked_preserve:
                    continue
                checked_preserve.add(req_id)
                rk_row_p = by_rk.get(req_id)
                slot_budget_gpu = float((slot.get("contract") or {}).get("budget", {}).get("gpu_hours") or 0)
                if slot.get("harvest_reconciled") is True:
                    if not _is_reconciled_harvest_rk(req_id) or req_id not in already_booked_preserve:
                        raise ValueError(f"harvest-reconciled slot {ik_p} ({req_id}) is not settled on Bridge/controller")
                    rh_m_p = (rk_row_p or {}).get("reconciled_harvest") or {}
                    add_g_p = _safe_nonneg_float((rk_row_p or {}).get("actual_gpuh"))
                    add_c_p = _safe_nonneg_float(rh_m_p.get("cpu_seconds"))
                    if add_g_p is None or add_g_p <= 0.0 or add_c_p is None:
                        raise ValueError(f"harvest-reconciled slot {ik_p} ({req_id}) has invalid Bridge cost")
                    _assert_booked_harvest_matches(
                        state, req_id, add_g_p, add_c_p, host_upgrades=rh_m_p.get("legacy_alias_upgrades")
                    )
                    if slot.get("reconciled_harvest") != rh_m_p:
                        raise ValueError(
                            f"harvest-reconciled slot {ik_p} ({req_id}) proof out of sync; run G sync-harvest-upgrade"
                        )
                    _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map, slot, req_id, science=False)
                    controller.bridge.ensure_gpu_available(
                        topic, req_id, required=True, allow_verified_reconciled_harvest=True
                    )
                elif slot.get("science_harvest_collected") is True:
                    if not _is_reconciled_science_harvest_rk_ops(req_id) or req_id not in already_booked_preserve:
                        raise ValueError(f"science-harvest slot {ik_p} ({req_id}) is not settled on Bridge/controller")
                    rsh_m_p = (rk_row_p or {}).get("reconciled_science_harvest") or {}
                    add_g_p = _safe_nonneg_float((rk_row_p or {}).get("actual_gpuh"))
                    add_c_p = _safe_nonneg_float(rsh_m_p.get("cpu_seconds"))
                    if add_g_p is None or add_g_p <= 0.0 or add_c_p is None:
                        raise ValueError(f"science-harvest slot {ik_p} ({req_id}) has invalid Bridge cost")
                    _assert_booked_harvest_matches(
                        state, req_id, add_g_p, add_c_p, host_upgrades=rsh_m_p.get("legacy_alias_upgrades")
                    )
                    if slot.get("reconciled_science_harvest") != rsh_m_p:
                        raise ValueError(
                            f"science-harvest slot {ik_p} ({req_id}) proof out of sync; run G sync-harvest-upgrade"
                        )
                    _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map, slot, req_id, science=True)
                    controller.bridge.ensure_gpu_available(
                        topic, req_id, required=True, allow_verified_science_harvest=True
                    )
                else:
                    slot_gpu = float((slot.get("cost") or {}).get("gpu_hours") or 0.0)
                    controller.bridge.ensure_gpu_available(
                        topic,
                        req_id,
                        required=(slot_budget_gpu > 0 or slot_gpu > 0.0),
                        allow_verified_zero_cost_cancelled=(slot_gpu == 0.0),
                        accounted_gpu_hours=(slot_gpu if slot_gpu > 0.0 else None),
                    )
            if not checked_preserve:
                controller.bridge.ensure_gpu_available(topic, f"{topic}-preserve-guard", required=False)

        zse_verified = bool(zero_side_effect_verified)
        reconciled_harvest_rks: list[str] = []
        if batch is not None and not preserve_batch:
            if any(slot.get("outcome") == "completed" for slot in (batch.get("items") or {}).values()):
                raise ValueError(
                    "ops-recover cannot archive a batch with completed scientific items; "
                    "settle the interrupted item in-place first (e.g. G reconcile <topic> --request <rk> --harvest-reconciled)"
                )
            active_execs = [
                k for k, slot in (batch.get("items") or {}).items()
                if slot.get("status") in {"requested", "started"}
                and not (slot.get("request") and _is_reconciled_harvest_rk(slot.get("request")))
            ]
            if active_execs and not zse_verified:
                raise ValueError(
                    "ops-recover with requested/started batch items requires --zero-side-effect-verified "
                    "or host harvest-reconciled actual-cost settlement"
                )
            blocking_reported = [
                k for k, slot in (batch.get("items") or {}).items()
                if slot.get("status") == "reported"
                and not (
                    slot.get("outcome") in {"infrastructure", "not_run"}
                    and slot.get("cost", {}).get("gpu_hours") == 0
                    and zse_verified
                )
            ]
            if blocking_reported:
                raise ValueError(
                    f"cannot archive batch with already reported items before acceptance: {blocking_reported}"
                )
            checked_reqs: set[str] = set()
            for slot in (batch.get("items") or {}).values():
                req_id = slot.get("request")
                if slot.get("status") == "started" and not req_id:
                    raise ValueError("started batch slot missing request id; cannot run ops-recover")
                if not req_id or req_id in checked_reqs:
                    continue
                checked_reqs.add(req_id)
                rk_row = by_rk.get(req_id)
                is_rh = _is_reconciled_harvest_rk(req_id)
                if is_rh:
                    reconciled_harvest_rks.append(req_id)
                    _verify_host_harvest_replies_for_slot(controller, state, by_rk, jobs_map, slot, req_id, science=False)
                if slot.get("status") == "started":
                    if not isinstance(rk_row, dict):
                        raise ValueError(
                            f"Bridge record missing for started execution request {req_id}; cannot verify zero side effect"
                        )
                    if not _is_bound_eng_rk(req_id, expected_attempt=slot.get("attempt")):
                        raise ValueError(
                            f"started execution request {req_id} failed generation/attempt binding check"
                        )
                if (rk_row or {}).get("status") == "reconcile_needed" and not zse_verified:
                    raise ValueError(f"cannot archive unreconciled execution request {req_id} without --zero-side-effect-verified")
                slot_gpu = float((slot.get("contract") or {}).get("budget", {}).get("gpu_hours") or 0)
                controller.bridge.ensure_gpu_available(
                    topic,
                    req_id,
                    required=(slot_gpu > 0 or is_rh),
                    allow_verified_zero_cost_cancelled=zse_verified,
                    allow_verified_reconciled_harvest=is_rh,
                )

        # Enforce the unified engineering circuit-breaker on ALL batch-archiving ops_recover paths (paid AND 0-GPU).
        if batch is not None and not preserve_batch:
            batch_rh_gpuh = sum(float((by_rk.get(rk) or {}).get("actual_gpuh") or 0.0) for rk in reconciled_harvest_rks)
            if batch_rh_gpuh > MAX_ENG_SINGLE_GPUH + _GPUH_EPS:
                raise ValueError(
                    f"ops-recover harvest batch cost ({batch_rh_gpuh:.4f} GPUh) exceeds single-batch circuit-breaker "
                    f"({MAX_ENG_SINGLE_GPUH} GPUh); escalate to scientific review"
                )
            streak_batches, streak_gpuh = _trailing_engineering_streak(state, controller=controller, area=area)
            if (streak_batches + 1) >= MAX_CONSECUTIVE_ENG_RETRIES or (streak_gpuh + batch_rh_gpuh) >= MAX_ENG_STREAK_GPUH - _GPUH_EPS:
                raise ValueError(
                    f"ops-recover would exceed engineering circuit-breaker "
                    f"(batches={streak_batches + 1}/{MAX_CONSECUTIVE_ENG_RETRIES}, "
                    f"streak_gpuh={streak_gpuh + batch_rh_gpuh:.4f}/{MAX_ENG_STREAK_GPUH}); escalate to scientific review"
                )

        # Strictly inherit frozen scientific inputs from the prior handoff without modification;
        # for history-queue recovery after accepted continuation, preserve the advanced research stage (P1-6).
        research = copy.deepcopy(old_handoff["research"])
        if has_history_queue_reconcile:
            last_cont = (state["history"][-1].get("continuation") or {})
            adv_stage = last_cont.get("stage") or (state.get("accepted") or {}).get("research_stage")
            if adv_stage is not None:
                research["stage"] = adv_stage
        extra_evidence = list(old_handoff.get("extra_evidence") or []) or None
        amendment = state.get("active_protocol_amendment")
        if amendment is None:
            amendment = old_handoff.get("protocol_amendment")

        next_state = copy.deepcopy(state)
        reopens = list(next_state.get("local_reopens") or [])
        reopen_idx = len(reopens) + 1
        archive_dir = area / "reopens" / f"r{reopen_idx:02d}_{old_handoff_sha[:8]}"
        # Deterministic audit object inside authority (no wall-clock timestamp) so retry after pre-tx crash is byte-identical.
        ops_audit_det = {
            "ops_recovery": True,
            "issued_by": "monitor",
            "mode": (
                "accept_only" if accept_only_recovery
                else ("in_place_batch" if in_place_batch_recovery
                      else ("science_harvest_accept" if science_harvest_accept_recovery
                            else ("replan_after_queue_reconcile" if has_history_queue_reconcile else "replan")))
            ),
            "reason": str(reason).strip(),
            "result_sha256": result_sha,
            "result_finished_at": result_obj["finished_at"],
            "zero_side_effect_verified": zse_verified,
        }
        if accept_only_recovery or in_place_batch_recovery or science_harvest_accept_recovery:
            ops_audit_det["batch_event"] = batch.get("event")
        ops_audit_log = dict(ops_audit_det, at=timestamp())

        if prior_plan_id and prior_plan_id in next_state["requests"]:
            next_state["requests"][prior_plan_id]["reopened_replaced"] = reopen_idx
        if prior_accept_id and prior_accept_id in next_state["requests"]:
            next_state["requests"][prior_accept_id]["reopened_replaced"] = reopen_idx
        next_state["pending_plan"] = None
        next_state["pending_acceptance"] = None
        if batch is not None and not preserve_batch:
            archived_batches = list(next_state.get("reopened_batches") or [])
            batch_rec = {
                "reopen_index": reopen_idx,
                "after_history_len": len(next_state.get("history") or []),
                "batch": copy.deepcopy(batch),
                "ops_recovery": ops_audit_log,
            }
            if reconciled_harvest_rks:
                already_booked = set(next_state.get("reconciled_harvest_rks") or [])
                booked_tids = set(next_state.get("reconciled_harvest_tids") or [])
                spent = next_state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
                booked_details: dict[str, dict] = {}
                for rh_rk in reconciled_harvest_rks:
                    rk_row = by_rk.get(rh_rk) or {}
                    rh_meta = rk_row.get("reconciled_harvest") or {}
                    tids = [str(tid) for tid in (rh_meta.get("task_ids") or []) if str(tid)]
                    overlap = sorted(set(tids) & booked_tids)
                    if rh_rk not in already_booked and overlap:
                        raise ValueError(f"reconciled harvest task_ids already booked by another request: {overlap}")
                    add_gpu = _safe_nonneg_float(rk_row.get("actual_gpuh"))
                    if add_gpu is None or add_gpu <= 0.0 or "cpu_seconds" not in rh_meta:
                        raise ValueError(f"reconciled harvest for {rh_rk} missing explicit positive GPUh or cpu_seconds")
                    add_cpu = _safe_nonneg_float(rh_meta["cpu_seconds"])
                    if add_cpu is None:
                        raise ValueError(f"reconciled harvest for {rh_rk} has invalid cpu_seconds")
                    if rh_rk not in already_booked:
                        spent["gpu_hours"] = round(float(spent.get("gpu_hours") or 0.0) + add_gpu, 6)
                        spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + add_cpu, 6)
                        already_booked.add(rh_rk)
                        booked_tids.update(tids)
                    else:
                        _assert_booked_harvest_matches(
                            next_state, rh_rk, add_gpu, add_cpu, host_upgrades=rh_meta.get("legacy_alias_upgrades")
                        )
                    b_det = {
                        "actual_gpuh": add_gpu,
                        "cpu_seconds": add_cpu,
                        "task_ids": tids,
                        "harvest_status": rh_meta.get("harvest_status"),
                    }
                    if rh_meta.get("legacy_alias_upgrades"):
                        b_det["legacy_alias_upgrades"] = copy.deepcopy(rh_meta["legacy_alias_upgrades"])
                    booked_details[rh_rk] = b_det
                next_state["reconciled_harvest_rks"] = sorted(already_booked)
                next_state["reconciled_harvest_tids"] = sorted(booked_tids)
                batch_rec["reconciled_actual_costs"] = booked_details
            archived_batches.append(batch_rec)
            next_state["reopened_batches"] = archived_batches
            next_state["batch"] = None

        authority = {
            "schema_version": 1, "topic": topic, "direction": pack["direction"],
            "direction_session": controller.direction_session(state), "generation": next_state["generation"],
            "registration": pointer(controller.repository, registration),
            "authorization": pack["authorization"], "due": due, "research": research,
            "reopen_index": reopen_idx,
            "previous_handoff_sha256": old_handoff_sha,
            "previous_result_sha256": result_sha,
            "ops_recovery": ops_audit_det,
        }
        if extra_evidence:
            authority["extra_evidence"] = list(extra_evidence)
        if amendment is not None:
            authority["protocol_amendment"] = amendment
            next_state["active_protocol_amendment"] = amendment

        raw = encoded(authority)
        new_sha = digest(raw)
        next_state["local_handoff"] = new_sha
        reopens.append({
            "index": reopen_idx, "at": ops_audit_log["at"],
            "previous_handoff_sha256": old_handoff_sha,
            "previous_result_sha256": result_sha,
            "new_handoff_sha256": new_sha,
            "ops_recovery": ops_audit_log,
            "archive_dir": archive_dir.relative_to(controller.repository).as_posix(),
        })
        next_state["local_reopens"] = reopens

        local = type(controller)(controller.root, repository=controller.repository, bridge=controller.bridge,
                                 ledger=controller.ledger, local=True)
        archived_zero_rks = []
        required_known_zero_rks = []
        archived_zero_receipt_snapshot: dict[str, dict[str, str | None]] = {}
        rh_set = set(reconciled_harvest_rks)
        if batch is not None and not preserve_batch and zse_verified:
            for slot in (batch.get("items") or {}).values():
                rid = slot.get("request")
                if not rid or rid in rh_set:
                    continue
                is_zero_slot = (
                    slot.get("status") in {"requested", "started"}
                    or (
                        slot.get("status") == "reported"
                        and slot.get("outcome") in {"infrastructure", "not_run"}
                        and slot.get("cost", {}).get("gpu_hours") == 0
                    )
                )
                if is_zero_slot and rid not in archived_zero_rks:
                    archived_zero_rks.append(rid)
                if slot.get("status") == "started" and rid not in required_known_zero_rks:
                    required_known_zero_rks.append(rid)
            if archived_zero_rks and hasattr(controller.bridge.host, "precheck_zero_cost_archived_requests"):
                controller.bridge.host.precheck_zero_cost_archived_requests(
                    archived_zero_rks, allow_unknown_without_reply=True,
                    require_known_rks=required_known_zero_rks,
                )
            if archived_zero_rks and next_state.get("reopened_batches"):
                archived_zero_receipt_snapshot = _book_archived_zero_gpu_cpu_seconds(
                    controller, next_state, next_state["reopened_batches"][-1], archived_zero_rks, batch
                )

        if accept_only_recovery:
            local.prepare_acceptance(area, next_state, due)
            armed_req = next_state["pending_acceptance"]
        elif in_place_batch_recovery or science_harvest_accept_recovery:
            ready_slots = [
                slot for slot in (next_state["batch"].get("items") or {}).values()
                if slot.get("status") == "ready"
            ]
            has_ready = bool(ready_slots)
            cap = effective_budget(next_state, area=area, repository=controller.repository)
            next_ready_fits = (
                has_ready
                and not exceeds(add_costs(next_state["spent"], ready_slots[0]["contract"]["budget"]), cap)
            )
            if not next_ready_fits or exceeds(next_state["spent"], cap):
                local.prepare_acceptance(area, next_state, due, close_unstarted=has_ready)
                armed_req = next_state["pending_acceptance"]
            else:
                armed_req = None
        else:
            local.prepare_plan(
                area, next_state, topic, research, due,
                extra_evidence=extra_evidence,
                override_contract={"override_analyze_cap": True},
                protocol_amendment=amendment,
            )
            armed_req = next_state["pending_plan"]

        next_raw = encoded(next_state)
        delivery = area / "codex_result_delivery.json"
        tx_payload = {
            "schema_version": 2,
            "topic": topic,
            "reopen_index": reopen_idx,
            "archive_dir": archive_dir.relative_to(controller.repository).as_posix(),
            "new_handoff_sha256": new_sha,
            "new_handoff_b64": base64.b64encode(raw).decode("ascii"),
            "previous_state_sha256": digest((area / "state.json").read_bytes()),
            "next_state_sha256": digest(next_raw),
            "next_state_b64": base64.b64encode(next_raw).decode("ascii"),
            "previous_delivery_sha256": digest(delivery.read_bytes()) if delivery.is_file() else None,
            "archived_zero_rks": archived_zero_rks,
            "required_known_zero_rks": required_known_zero_rks,
            "archived_zero_receipt_snapshot": archived_zero_receipt_snapshot,
            "allow_unknown_without_reply": True,
            "zero_reason": f"zero-cost archived via {topic} ops-recover r{reopen_idx:02d} (monitor verified)",
        }
        atomic(area / REOPEN_TX, encoded(tx_payload))
        try:
            _finalize_reopen_tx(controller, area)
        except ValueError:
            if (area / "state.json").read_bytes() != next_raw and (area / REOPEN_TX).is_file():
                (area / REOPEN_TX).unlink(missing_ok=True)
            raise
        state.clear()
        state.update(next_state)
        return {
            "topic": topic, "reopen_index": reopen_idx, "ops_recovery": True,
            "mode": ops_audit_det["mode"],
            "handoff": pointer(controller.repository, area / HANDOFF),
            "request": armed_req, "due": due,
            "archived_to": archive_dir.relative_to(controller.repository).as_posix(),
        }


def read_state(area):
    path = area / "state.json"
    if path.resolve() != path:
        raise ValueError("redirected topic state")
    return read_object(path.read_bytes())


def validate_binding(controller, area, state, *, require_live_direction=True):
    handoff_path = area / HANDOFF
    if handoff_path.resolve() != handoff_path or (area / RESULT).exists():
        raise ValueError("local handoff is closed or redirected")
    raw = handoff_path.read_bytes()
    handoff = read_object(raw)
    pack = state["pack"]
    if (not state.get("local_handoff") or digest(raw) != state["local_handoff"]
            or handoff["topic"] != pack["topic"] or handoff["direction"] != pack["direction"]
            or handoff["direction_session"] not in {controller.direction_session(state),
                                                     *(entry["from"] for entry in state["handoffs"])}
            or handoff["authorization"] != pack["authorization"]
            or evidence(controller.repository, handoff["registration"], [area]) != encoded(pack)):
        raise ValueError("local handoff does not match the frozen registration and origin")
    if require_live_direction:
        try:
            controller.check_direction(state)
        except (OSError, ValueError) as exc:
            raise OriginUnavailable(f"Waiting for confirmed direction rebind: {exc}") from exc
    return handoff


def publish_result(controller, area, state, outcome, reason, *, review_kind=None):
    accepted = state.get("accepted")
    record = {"schema_version": 1, "topic": state["pack"]["topic"], "outcome": outcome, "reason": reason,
              "handoff_sha256": state["local_handoff"], "direction": state["pack"]["direction"],
              "direction_session": controller.direction_session(state), "finished_at": timestamp(),
              "spent": state["spent"], "accepted": accepted["acceptance"] if accepted else None,
              "closeout": accepted["closeout"] if accepted else None,
              "pending_plan": state["pending_plan"], "pending_acceptance": state["pending_acceptance"],
              "batch": state["batch"], "history": [entry["acceptance"] for entry in state["history"]]}
    if outcome == "review":
        record["review_kind"] = review_kind or REVIEW_KIND_SCIENTIFIC
    if state.get("planning_terminal"):
        record["planning_terminal"] = state["planning_terminal"]
    immutable(area / RESULT, encoded(record))


def deliver(controller, area):
    """Publish one terminal notice: engineering reviews go to monitor (bypassing direction lock); others to direction."""
    receipt = area / "codex_result_delivery.json"
    if receipt.exists():
        return
    queue = controller.bridge.state_path.parent
    record = read_object((area / RESULT).read_bytes())
    mail = controller.bridge.host.ar_mail
    is_eng_review = (record.get("outcome") == "review" and record.get("review_kind") == REVIEW_KIND_ENGINEERING)
    if is_eng_review:
        to = mail.check_address("monitor", queue)
        subject = f"[GPT工程运维] {record['topic']} engineering-review"
        session_tag = "monitor"
    else:
        active, _ = controller.bridge.lane(record["direction"])
        state = read_state(area)
        if active != controller.direction_session(state):
            raise OriginUnavailable("Terminal result awaits confirmed direction rebind")
        to = mail.check_address(record["direction"], queue)
        subject = f"[GPT自主实验] {record['topic']} {record['outcome']}"
        session_tag = active
    msg = mail.make_message("gpt", to, subject, record["reason"][:2500], [str(area / RESULT)])
    stamp = utc_stamp(record["finished_at"]).strftime("%Y%m%dT%H%M%SZ")
    mid = stamp + "-" + record["handoff_sha256"][:8]
    msg["id"], msg["sent_at"] = mid, record["finished_at"]
    box = mail._box(to, queue)
    with mail._box_lock(box):
        for status in ("new", "done"):
            path = box / status / f"{mid}.json"
            if path.is_file():
                found = read_object(path.read_bytes())
                if not all(found.get(key) == value for key, value in msg.items()):
                    raise ValueError("terminal notice conflicts with the original mailbox receipt")
                break
        else:
            mail._write_new(box / "new" / f"{mid}.json", msg)
    immutable(receipt, encoded({"id": mid, "to": to, "session": session_tag}))


def validate_request(controller, area, state, rec, *, recovery=False):
    authority = validate_binding(controller, area, state)
    topic, role, rid = rec["topic"], rec["role"], rec["id"]
    if rec.get("local_handoff") != state["local_handoff"] or rec.get("mail"):
        raise ValueError("request was not armed by this local handoff")
    if stopped(area, topic) and role != "accept":
        raise ValueError("topic stopped before dispatch")
    path = controller.repository / rec["request"]
    if path.resolve() != path or digest(path.read_bytes()) != rec["request_sha256"]:
        raise ValueError("local request or original evidence has changed")
    if controller.bridge.inspect(path, authority["direction"], local=True) != rec["contract"]:
        raise ValueError("Bridge contract changed before local dispatch")
    if role == "execution":
        batch = state["batch"]
        selected = [] if batch is None else [item for item, slot in batch["items"].items()
                                             if slot.get("request") == rid and (
                                                 slot["status"] == "requested"
                                                 or recovery and slot["status"] == "started")]
        if len(selected) != 1:
            raise ValueError("no signed current local execution request")
        controller.active_item(area, state, selected[0])
        if rec["contract"]["allow_gpu"] and not recovery:
            controller.bridge.ensure_gpu_available(topic, rid)
    elif state["pending_plan" if role == "plan" else "pending_acceptance"] != rid:
        raise ValueError("request is outside the current local batch")
    return path


def _original_start_token(attempt_dir, marker, log):
    token_path = attempt_dir / "start-token.json"
    if token_path.resolve() != token_path:
        raise ValueError("original start-token file is redirected")
    if token_path.is_file():
        item = read_object(token_path.read_bytes())
        if (item.get("request"), item.get("attempt")) != (marker["request"], marker["attempt"]):
            raise ValueError("original start-token file has a conflicting identity")
        token = item.get("token")
        if text(token) and digest(token.encode()) == marker["token_sha256"]:
            return token
        raise ValueError("original start-token file does not match the start marker")
    if log.resolve() == log and log.is_file():
        matching = False
        with log.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("=== "):
                    matching = f" ({marker['attempt']}) profile=" in line
                elif matching and line.startswith("{") and '"item.completed"' in line:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    item = event.get("item", {})
                    if (not isinstance(item, dict) or item.get("type") != "command_execution"
                            or not re.search(r"\bgeneral\.py\b[^\r\n]*\bstart\b", str(item.get("command", "")), re.I)):
                        continue
                    for output in str(item.get("aggregated_output", "")).splitlines():
                        if not output.lstrip().startswith("{"):
                            continue
                        try:
                            result = json.loads(output)
                        except ValueError:
                            continue
                        if not isinstance(result, dict):
                            continue
                        if result.get("ok") is True and isinstance(result.get("result"), dict):
                            result = result["result"]
                        token = result.get("token")
                        if ((result.get("topic"), result.get("item"), result.get("attempt"))
                                == (marker["topic"], marker["item"], marker["attempt"])
                                and text(token) and digest(token.encode()) == marker["token_sha256"]):
                            return token
    raise ValueError("original start token is unavailable")


def validate_recovery(controller, area, state, rec, job, *, receipt_only=False):
    """Bind recovery to the original local request; never claim a replacement."""
    if (area / REOPEN_TX).exists():
        raise OriginUnavailable("local handoff has an unfinished reopen transaction")
    authority = validate_binding(controller, area, state)
    rid, attempt, role = rec["id"], job["attempt_id"], rec["role"]
    topic = state["pack"]["topic"]
    path = controller.repository / rec["request"]
    if (job.get("sender") != "codex-local" or job.get("request") != str(path)
            or rec.get("local_handoff") != job.get("local_handoff") or rec.get("mail")
            or job.get("contract") != rec["contract"] or rec["contract"].get("topic") != topic
            or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", attempt)
            or path.resolve() != path or digest(path.read_bytes()) != rec["request_sha256"]):
        raise ValueError("recovery does not match the original local request")
    attempt_dir = path.parent / "attempts" / attempt
    if attempt_dir.resolve() != attempt_dir:
        raise ValueError("redirected original attempt directory")
    batch = state["batch"]
    selected = [] if batch is None else [(item, slot) for item, slot in batch["items"].items()
                                         if slot.get("request") == rid and slot["status"] in {"requested", "started"}]
    if role == "execution" and len(selected) != 1:
        raise ValueError("original execution is no longer the current signed item")
    if role in {"plan", "accept"} and state[
            "pending_plan" if role == "plan" else "pending_acceptance"] != rid:
        raise ValueError("original read-only request is no longer current")
    if receipt_only:
        if role == "execution" and (selected[0][1]["status"] != "started" or selected[0][1]["attempt"] != attempt):
            raise ValueError("original execution receipt has no corresponding start")
        return {"path": path, "mode": "receipt"}
    if utc_stamp(authority["due"]) <= datetime.now(timezone.utc):
        raise ValueError("original handoff deadline has elapsed")
    if role != "accept":
        strategy = controller.strategy(topic)
        if strategy["stopped"] or strategy["triggers"]:
            raise ValueError("original research is stopped or awaiting strategic review")
    validate_request(controller, area, state, rec, recovery=True)
    if role in {"plan", "accept"}:
        return {"path": path, "mode": role}
    if role != "execution":
        raise ValueError("unrecognized original recovery role")
    item, slot = selected[0]
    if exceeds(add_costs(state["spent"], slot["contract"]["budget"]),
               effective_budget(state, area=area, repository=controller.repository)):
        raise ValueError("original item no longer fits the authorized cumulative budget")
    workdir = scoped(controller.repository, slot["workdir"])
    start_path = path.with_name("start.json")
    if (start_path.resolve() != start_path or (path.parent / "start-denied.json").exists()):
        raise ValueError("original start is denied or redirected")
    queue = controller.bridge.state_path.parent
    intent = attempt_dir / "gpu-submission.json"
    if intent.resolve() != intent:
        raise ValueError("redirected original GPU submission journal")
    rows = []
    if rec["contract"]["allow_gpu"]:
        store = queue / "gpu_tasks.json"
        snapshot = read_object(store.read_bytes())
        tasks, next_id = snapshot.get("tasks"), snapshot.get("next")
        if (not isinstance(tasks, list) or type(next_id) is not int or next_id < 1
                or any(not isinstance(row, dict) or not re.fullmatch(r"T\d+", str(row.get("id", "")))
                       or not 0 < int(row["id"][1:]) < next_id for row in tasks)
                or len({row["id"] for row in tasks}) != len(tasks)):
            raise ValueError("original GPU queue snapshot is unavailable")
        rows = [row for row in tasks if row.get("argv_task") == rid]
        if any(rid in str(row.get("note") or "") and row.get("argv_task") != rid for row in tasks):
            raise ValueError("GPU queue note matches the request without its exact task identity")
        if len(rows) > 1:
            raise ValueError("original request has ambiguous GPU queue records")
        if any(row.get("topic") == topic and row not in rows
               and (row.get("status") not in {"done", "failed", "cancelled"} or row.get("reconcile_needed"))
               for row in tasks):
            raise ValueError("another same-topic GPU request is running or unreconciled")
    if slot["status"] == "requested":
        if start_path.exists() or workdir.exists() or intent.exists() or rows:
            raise ValueError("an original start or submission is only partially committed")
        return {"path": path, "mode": "unstarted"}
    marker = read_object(start_path.read_bytes())
    expected = dict(topic=topic, item=item, event=batch["event"], request=rid, attempt=attempt,
                    token_sha256=slot["token_sha256"])
    if slot["attempt"] != attempt or any(marker.get(key) != value for key, value in expected.items()):
        raise ValueError("start marker and signed item do not identify this attempt")
    token = _original_start_token(attempt_dir, marker, queue / "gpt_bridge_logs" / f"local-{rid}.log")
    if rows:
        row = rows[0]
        queue_id = row.get("id")
        binding = row.get("codex_general")
        if (row.get("topic") != topic or row.get("lane") != "gpt"
                or not isinstance(queue_id, str) or not re.fullmatch(r"T\d+", queue_id)
                or sum(other.get("id") == queue_id for other in tasks) != 1
                or binding is not None and (
                    not isinstance(binding, dict)
                    or (binding.get("topic"), binding.get("request"), binding.get("attempt")) !=
                    (topic, rid, attempt))):
            raise ValueError("GPU queue row does not bind this original attempt")
        if intent.exists():
            journal = read_object(intent.read_bytes())
            if ((journal.get("topic"), journal.get("request"), journal.get("attempt")) != (topic, rid, attempt)
                    or journal.get("id") not in (None, queue_id)
                    or binding is not None and journal.get("payload_sha256") != binding.get("payload_sha256")):
                raise ValueError("original GPU submission journal conflicts with its queue row")
        if row.get("status") not in {"done", "failed", "cancelled"} or row.get("reconcile_needed"):
            raise OriginUnavailable(f"waiting for verified terminal state of original GPU job {queue_id}")
        from general_bridge import load_queue, reservation_path

        pending = reservation_path(load_queue(queue, controller.repository), row.get("argv") or [])
        if pending is None or not pending.is_relative_to(workdir):
            raise OriginUnavailable("original GPU output path could not be verified")
        if os.path.lexists(pending) or any(root.is_dir() and any(root.rglob("*.pending"))
                                            for root in (workdir, attempt_dir)):
            raise OriginUnavailable(f"waiting for original remote reservation of GPU job {queue_id}")
        return {"path": path, "mode": "collect_gpu", "token": token, "gpu_id": queue_id}
    if intent.exists():
        if not rec["contract"]["allow_gpu"] or intent.resolve() != intent:
            raise ValueError("unexpected or redirected GPU submission intent")
        from general_gpu_resume import can_retry_intent

        if not can_retry_intent(queue, intent):
            raise OriginUnavailable("original GPU submission intent remains unverified")
    if any(root.is_dir() and any(root.rglob("*.pending")) for root in (workdir, attempt_dir)):
        raise OriginUnavailable("original execution has an unresolved reservation")
    prep = attempt_dir / "local-prep.json"
    if prep.resolve() != prep:
        raise ValueError("original local preparation marker is redirected")
    expected_prep = dict(schema_version=1, phase="local_preparation", request=rid, attempt=attempt,
                         packet_sha256=rec["packet"]["sha256"], token_sha256=slot["token_sha256"],
                         workdir=slot["workdir"])
    if read_object(prep.read_bytes()) != expected_prep:
        raise ValueError("original local preparation checkpoint could not be verified")
    return {"path": path, "mode": "local_prep", "token": token}


def _slot_code_signature(items):
    """Content-only SHA-256 multiset across code artifacts (invariant to item key and filename)."""
    sig = []
    for k in sorted(items.keys()):
        arts = (items[k] or {}).get("artifacts") or []
        for a in arts:
            if not isinstance(a, dict):
                continue
            p = str(a.get("path") or "")
            sha = str(a.get("sha256") or "")
            if Path(p).suffix.lower() in _CODE_EXTS and sha:
                sig.append(sha)
    return tuple(sorted(set(sig)))


def _slot_findings_signature(items):
    """Normalized findings signature across all items (invariant to item key and full path separators)."""
    norm = []
    for k in sorted(items.keys()):
        finds = (items[k] or {}).get("findings") or []
        for f in finds:
            unified = str(f).replace("\\", "/").strip()
            s = _WORK_SEG_RE.sub("gpt-work/<rk>/", unified)
            if s:
                norm.append(s)
    return tuple(sorted(set(norm)))


def _batch_unchanged_paid_repeat(prev_items, last_items):
    """Circuit-breaker: stop if two consecutive paid engineering batches changed no script/finding."""
    prev_gpu = sum(float((s.get("cost") or {}).get("gpu_hours") or 0.0) for s in prev_items.values())
    last_gpu = sum(float((s.get("cost") or {}).get("gpu_hours") or 0.0) for s in last_items.values())
    if prev_gpu <= 0.0 or last_gpu <= 0.0:
        return False
    prev_code = _slot_code_signature(prev_items)
    last_code = _slot_code_signature(last_items)
    if prev_code and last_code:
        return prev_code == last_code
    if not prev_code and not last_code:
        prev_f = _slot_findings_signature(prev_items)
        last_f = _slot_findings_signature(last_items)
        return bool(last_f) and prev_f == last_f
    return False


_VERIFIED_AUX_VERSION_KINDS = frozenset({"auxiliary", "archive"})


def _batch_has_verified_science(entry, *, controller=None, area=None):
    """Return True only when execution reported completed AND independent acceptance corroborated clean completion.

    - Requires a readable, verified acceptance record (missing acceptance never returns True).
    - Research completion: at least one completed item, a `research` closeout version, and at least one accepted
      path with substantive impact (`changed`/`unchanged`) and non-infrastructure/implementation failure_scope.
    - Auxiliary/archive completion (e.g., completed baseline/Stage-0 calibration without claiming a research version):
      ALL items completed, ALL closeout versions in `{auxiliary, archive}` (no mixed infra/not_run versions), and
      ALL accepted paths report `failure_scope == "none"` (never `any()`).
    """
    items = entry.get("items") or {}
    if not isinstance(items, dict) or not items:
        return False
    if not any(isinstance(slot, dict) and slot.get("outcome") == "completed" for slot in items.values()):
        return False
    closeout = entry.get("closeout")
    versions = closeout.get("versions") if isinstance(closeout, dict) else None
    if not isinstance(versions, list) or not versions or not all(isinstance(v, dict) for v in versions):
        return False
    ver_kinds = [v.get("kind") for v in versions]

    acc_ref = entry.get("acceptance")
    if not (isinstance(acc_ref, dict) and acc_ref.get("path") and controller is not None and area is not None):
        return False
    try:
        acc_obj = read_object(evidence(controller.repository, acc_ref, [area]))
    except (OSError, ValueError):
        return False
    paths = acc_obj.get("paths")
    if not isinstance(paths, dict) or not paths or not all(isinstance(p, dict) for p in paths.values()):
        return False

    if "research" in ver_kinds:
        return any(
            p.get("impact") in {"changed", "unchanged"}
            and p.get("failure_scope") not in {"implementation", "infrastructure"}
            for p in paths.values()
        )
    if all(k in _VERIFIED_AUX_VERSION_KINDS for k in ver_kinds):
        if not all(isinstance(slot, dict) and slot.get("outcome") == "completed" for slot in items.values()):
            return False
        return all(p.get("failure_scope") == "none" for p in paths.values())
    return False


def _safe_nonneg_float(val):
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def _assert_booked_harvest_matches(state, rh_rk, add_gpu, add_cpu, *, host_upgrades=None):
    """Fail-closed if an already-booked harvest request was upgraded on Bridge without G sync-harvest-upgrade."""
    booked_entries = []
    rec = (state.get("requests") or {}).get(rh_rk)
    if isinstance(rec, dict):
        for mk in ("harvest_reconcile", "science_harvest_collect"):
            meta = rec.get(mk)
            if isinstance(meta, dict):
                booked_entries.append((mk, meta))
    for rb in (state.get("reopened_batches") or []):
        if isinstance(rb, dict):
            rc_map = rb.get("reconciled_actual_costs")
            if isinstance(rc_map, dict) and isinstance(rc_map.get(rh_rk), dict):
                booked_entries.append(("reopened_batches.reconciled_actual_costs", rc_map[rh_rk]))
    if not booked_entries:
        raise ValueError(
            f"reconciled harvest for {rh_rk} is marked booked but lacks controller cost metadata; "
            "run G sync-harvest-upgrade or audit state before archiving"
        )
    for label, entry in booked_entries:
        bg = _safe_nonneg_float(entry.get("actual_gpuh"))
        bc = _safe_nonneg_float(entry.get("cpu_seconds"))
        if bg is None or bc is None:
            raise ValueError(f"reconciled harvest for {rh_rk} has invalid booked cost in {label}")
        if abs(bg - add_gpu) > 1e-6 or abs(bc - add_cpu) > 1e-3:
            raise ValueError(
                f"reconciled harvest for {rh_rk} was upgraded on Bridge "
                f"(gpu={add_gpu}, cpu={add_cpu}) vs controller {label} "
                f"(gpu={bg}, cpu={bc}); run G sync-harvest-upgrade first"
            )
        if bool(host_upgrades) and (entry.get("legacy_alias_upgrades") or None) != host_upgrades:
            raise ValueError(
                f"reconciled harvest for {rh_rk} has unsynced Bridge legacy_alias_upgrades vs controller {label}; "
                "run G sync-harvest-upgrade first"
            )


_ACTIVE_BRIDGE_STATUSES = frozenset({"running", "recovery_pending", "local_retry", "retry"})


def _active_topic_bridge_rks(by_rk, jobs_map, topic):
    """Return Bridge request keys for `topic` that are still running, queued for retry, or holding live PIDs."""
    active = []
    for rk, row in (by_rk or {}).items():
        if not isinstance(row, dict) or row.get("topic") != topic:
            continue
        mid = row.get("primary_mail")
        job = (jobs_map or {}).get(mid) if isinstance(mid, str) else None
        if (row.get("status") in _ACTIVE_BRIDGE_STATUSES
                or (isinstance(job, dict) and (
                    job.get("status") in _ACTIVE_BRIDGE_STATUSES
                    or job.get("pid") is not None
                    or job.get("worker_pid") is not None
                ))):
            active.append(rk)
    return active


def _batch_is_manager_adjudicated_closeout(state, entry):
    """Return True iff `entry` was explicitly closed out to acceptance via manager `close_unstarted_to_accept` approval."""
    ev = entry.get("event") if isinstance(entry, dict) else None
    if not ev:
        return False
    return any(
        isinstance(r, dict)
        and r.get("mode") == "close_unstarted_to_accept"
        and r.get("batch_event") == ev
        and isinstance(r.get("approval"), dict)
        and not r.get("ops_recovery")
        for r in (state.get("local_reopens") or [])
    )


def _trailing_engineering_streak(state, *, controller=None, area=None):
    """Count trailing consecutive non-verified-science engineering batches & GPUh across history + reopened batches."""
    history = state.get("history") or []
    last_completed_idx = -1
    for idx, entry in enumerate(history):
        if (_batch_has_verified_science(entry, controller=controller, area=area)
                or _batch_is_manager_adjudicated_closeout(state, entry)):
            last_completed_idx = idx
    streak_batches = 0
    streak_gpuh = 0.0
    for entry in history[last_completed_idx + 1:]:
        items = entry.get("items") or {}
        if not items:
            continue
        streak_batches += 1
        for slot in items.values():
            fv = _safe_nonneg_float((slot.get("cost") or {}).get("gpu_hours", 0.0))
            if fv is not None:
                streak_gpuh += fv
    min_hist_len = last_completed_idx + 1
    for rb in (state.get("reopened_batches") or []):
        after_h = rb.get("after_history_len")
        if isinstance(after_h, int) and after_h < min_hist_len:
            continue
        costs = rb.get("reconciled_actual_costs")
        ops_meta = rb.get("ops_recovery")
        is_ops_batch = isinstance(ops_meta, dict) and ops_meta.get("ops_recovery") is True
        rb_gpuh = 0.0
        if isinstance(costs, dict) and costs:
            rb_gpuh = sum(
                fv
                for meta in costs.values()
                if isinstance(meta, dict)
                and (fv := _safe_nonneg_float(meta.get("actual_gpuh") or 0.0)) is not None
            )
        if rb_gpuh > 0.0 or is_ops_batch:
            streak_batches += 1
            streak_gpuh += rb_gpuh
    return streak_batches, streak_gpuh


def _is_manager_closed_to_accept_handoff(state, batch_ev):
    """Return True iff the active local_handoff traces back via 0+ accept_only ops-recoveries to a manager close_unstarted_to_accept for batch_ev."""
    if not batch_ev:
        return False
    cur_h = state.get("local_handoff")
    by_new_h = {
        r.get("new_handoff_sha256"): r
        for r in (state.get("local_reopens") or [])
        if isinstance(r, dict) and r.get("new_handoff_sha256")
    }
    seen_h = set()
    while cur_h and cur_h not in seen_h:
        seen_h.add(cur_h)
        rec_r = by_new_h.get(cur_h)
        if not isinstance(rec_r, dict):
            return False
        if (rec_r.get("mode") == "close_unstarted_to_accept"
                and rec_r.get("batch_event") == batch_ev
                and isinstance(rec_r.get("approval"), dict)):
            return True
        ops_r = rec_r.get("ops_recovery")
        if (isinstance(ops_r, dict)
                and ops_r.get("mode") == "accept_only"
                and ops_r.get("batch_event") == batch_ev):
            cur_h = rec_r.get("previous_handoff_sha256")
            continue
        return False
    return False


def _engineering_sign_streak(state, *, controller=None, area=None):
    """Return (enforce_eng_cap, streak_gpuh) for pre-sign circuit-breaker enforcement on local autonomous retries."""
    history = state.get("history") or []
    hist_tail_is_eng = bool(history) and not (
        _batch_has_verified_science(history[-1], controller=controller, area=area)
        or _batch_is_manager_adjudicated_closeout(state, history[-1])
    )
    reopened = state.get("reopened_batches") or []
    trailing_reopens = [
        rb for rb in reopened
        if isinstance(rb, dict)
        and (not isinstance(rb.get("after_history_len"), int) or rb["after_history_len"] >= len(history))
    ]
    trailing_ops = any(
        isinstance(rb.get("ops_recovery"), dict) and rb["ops_recovery"].get("ops_recovery") is True
        for rb in trailing_reopens
    )
    cur_handoff = state.get("local_handoff")
    cur_reopen = None
    if cur_handoff:
        for lr in reversed(state.get("local_reopens") or []):
            if isinstance(lr, dict) and lr.get("new_handoff_sha256") == cur_handoff:
                cur_reopen = lr
                break

    # Determine authorization from the CURRENT handoff's matching reopen record BEFORE consulting historical
    # reopened_batches shortcuts so mixed monitor/manager reopens at the same history length are never ambiguous.
    if cur_reopen is not None:
        reqs = state.get("requests") or {}
        tail_items = (history[-1].get("items") or {}) if history else {}
        tail_rks = [
            slot.get("request")
            for slot in tail_items.values()
            if isinstance(slot, dict) and slot.get("request")
        ]
        tail_known_prior = bool(tail_rks) and all(
            isinstance(reqs.get(rk), dict)
            and text(reqs[rk].get("local_handoff"))
            and reqs[rk].get("local_handoff") != cur_handoff
            for rk in tail_rks
        )
        is_cur_ops = isinstance(cur_reopen.get("ops_recovery"), dict) and cur_reopen["ops_recovery"].get("ops_recovery") is True
        is_cur_mgr = isinstance(cur_reopen.get("approval"), dict) and not cur_reopen.get("ops_recovery")
        if is_cur_ops:
            # A monitor ops-recovery is NEVER a manager-approved fresh scientific authorization —
            # EXCEPT when it is a read-only accept_only recovery of a batch explicitly adjudicated via
            # manager close_unstarted_to_accept (which already carries fresh manager authorization for the next plan).
            if history and tail_known_prior and _is_manager_closed_to_accept_handoff(state, history[-1].get("event")):
                return False, 0.0
            # Otherwise evaluate the actual trailing engineering streak unconditionally so any unverified engineering
            # history or paid ops-archived execution batch enforces caps, while pure zero-side-effect
            # pre-GPU-submission ops recoveries (zero trailing infra history & zero trailing GPU spend)
            # can re-run the original authorized scientific plan without tripping the 0.15 GPUh cap.
            streak_batches, streak_gpuh = _trailing_engineering_streak(state, controller=controller, area=area)
            trailing_ops_all_zse = (
                bool(trailing_reopens)
                and any(
                    isinstance(rb.get("ops_recovery"), dict) and rb["ops_recovery"].get("ops_recovery") is True
                    for rb in trailing_reopens
                )
                and all(
                    not rb.get("reconciled_actual_costs")
                    and (
                        not isinstance(rb.get("ops_recovery"), dict)
                        or (
                            rb["ops_recovery"].get("ops_recovery") is True
                            and rb["ops_recovery"].get("zero_side_effect_verified") is True
                        )
                    )
                    for rb in trailing_reopens
                )
            )
            if streak_batches == 0 or (not hist_tail_is_eng and streak_gpuh == 0.0 and trailing_ops_all_zse):
                return False, 0.0
            return True, streak_gpuh
        if is_cur_mgr:
            if not history or tail_known_prior:
                return False, 0.0
            if not hist_tail_is_eng:
                return False, 0.0
            _, streak_gpuh = _trailing_engineering_streak(state, controller=controller, area=area)
            return True, streak_gpuh

    # Fallback when cur_handoff has no matching local_reopens entry (initial handoff or legacy fixture):
    if not hist_tail_is_eng and not trailing_ops:
        return False, 0.0
    if trailing_reopens and not trailing_ops:
        return False, 0.0
    _, streak_gpuh = _trailing_engineering_streak(state, controller=controller, area=area)
    return True, streak_gpuh


def can_retry_engineering(controller, state, *, tasks_snapshot=None):
    """Allow up to 4 consecutive engineering self-repair batches within budget & safety circuit-breakers."""
    history = state.get("history") or []
    if not history:
        return False
    last = history[-1].get("items") or {}
    if not last:
        return False

    topic = state["pack"]["topic"]
    area = controller.path(topic)
    cap = effective_budget(state, area=area, repository=controller.repository)
    if exceeds(state["spent"], cap) or not any(state["spent"][k] < cap[k] for k in RESOURCES):
        return False

    hist_streak_batches = 0
    for batch_entry in reversed(history):
        items = batch_entry.get("items") or {}
        if (not items
                or _batch_has_verified_science(batch_entry, controller=controller, area=area)
                or _batch_is_manager_adjudicated_closeout(state, batch_entry)):
            break
        batch_gpuh = 0.0
        for slot in items.values():
            if slot.get("outcome") not in {"not_run", "infrastructure"}:
                return False
            fv = _safe_nonneg_float((slot.get("cost") or {}).get("gpu_hours", 0.0))
            if fv is None:
                return False
            if fv > MAX_ENG_SINGLE_GPUH + _GPUH_EPS:
                return False
            batch_gpuh += fv
        if batch_gpuh > MAX_ENG_SINGLE_GPUH + _GPUH_EPS:
            return False
        hist_streak_batches += 1

    if hist_streak_batches == 0:
        return False
    total_streak_batches, total_streak_gpuh = _trailing_engineering_streak(state, controller=controller, area=area)
    if total_streak_batches >= MAX_CONSECUTIVE_ENG_RETRIES or total_streak_gpuh >= MAX_ENG_STREAK_GPUH - _GPUH_EPS:
        return False
    if hist_streak_batches >= 2 and _batch_unchanged_paid_repeat(history[-2]["items"], last):
        return False

    batch_rks = [slot["request"] for slot in last.values() if isinstance(slot, dict) and slot.get("request")]
    bstate_cr = controller.bridge.state()
    by_rk_cr = bstate_cr.get("by_request_key") if isinstance(bstate_cr, dict) else None
    known_rks_cr = set(state.get("requests") or ()) | (set(by_rk_cr) if isinstance(by_rk_cr, dict) else set())
    if tasks_snapshot is not None:
        tasks_snap = tasks_snapshot
    else:
        qpath_cr = controller.bridge.state_path.parent / "gpu_tasks.json"
        if not qpath_cr.exists():
            tasks_snap = False
        else:
            try:
                qraw_cr = read_object(qpath_cr.read_bytes()).get("tasks")
                tasks_snap = qraw_cr if isinstance(qraw_cr, list) else "UNPARSEABLE"
            except (OSError, ValueError):
                tasks_snap = "UNPARSEABLE"
    for slot in last.values():
        if not isinstance(slot, dict) or not slot.get("request"):
            continue
        slot_gpu = float((slot.get("cost") or {}).get("gpu_hours") or 0.0)
        try:
            controller.bridge.ensure_gpu_available(
                topic,
                slot["request"],
                required=slot["contract"]["budget"]["gpu_hours"] > 0,
                allow_verified_zero_cost_cancelled=(slot_gpu == 0.0),
                accounted_gpu_hours=(slot_gpu if slot_gpu > 0.0 else None),
                tasks_snapshot=tasks_snap,
                known_requests=known_rks_cr,
            )
        except ValueError as exc:
            disp_ids = _disputed_queue_task_ids(
                controller, topic, batch_rks, tasks_snapshot=tasks_snap, known_requests=known_rks_cr
            )
            disp_tag = ",".join(disp_ids) if disp_ids else "NONE"
            raise ResourceCostMismatch(
                f"{slot['request']}: queue_reconcile_required disputed_tasks={disp_tag} | {exc}"
            ) from exc
    return True


def advance(controller, topic, enqueue):
    """Perform durable local transitions until the next model attempt or terminal result."""
    area = controller.path(topic)
    try:
        with lock(area / ".lock"):
            if (area / HANDOFF_TX).is_file():
                _finalize_handoff_tx(controller, area)
            if (area / REOPEN_TX).is_file():
                _finalize_reopen_tx(controller, area)
            state = read_state(area)
            result_exists = (area / RESULT).exists()
    except OSError as exc:
        raise OriginUnavailable(f"Topic transaction lock busy; deferring local advance: {exc}") from exc
    if not state.get("local_handoff"):
        return
    if result_exists:
        deliver(controller, area)
        return

    def conclude(outcome, reason, *, review_kind=None):
        publish_result(controller, area, state, outcome, reason, review_kind=review_kind)
        deliver(controller, area)

    try:
        # Validate handoff integrity without blocking engineering reconcile_needed delivery on direction rotation.
        authority = validate_binding(controller, area, state, require_live_direction=False)
        due = authority["due"]
        batch = state["batch"]
        current = state["pending_plan"] or state["pending_acceptance"]
        if batch and not current:
            current = next((slot["request"] for slot in batch["items"].values()
                            if slot["status"] in {"requested", "started"}), None)
        expired = utc_stamp(due) <= datetime.now(timezone.utc)
        if current:
            rec = state["requests"][current]
            bridge = controller.bridge.state()
            row = bridge.get("by_request_key", {}).get(current, {})
            status = row.get("status")
            if status == "reconcile_needed":
                conclude("review", f"{current}: {row.get('note', 'original attempt needs resource reconciliation')}",
                         review_kind=REVIEW_KIND_ENGINEERING)
                return
            if status == "done" and rec["role"] == "execution" and (
                isinstance(row.get("reconciled_harvest"), dict)
                or isinstance(row.get("reconciled_science_harvest"), dict)
            ):
                kind_lbl = "science" if isinstance(row.get("reconciled_science_harvest"), dict) else "infrastructure"
                conclude(
                    "review",
                    f"{current}: host-verified {kind_lbl} harvest settled; awaiting monitor settlement and ops-recover",
                    review_kind=REVIEW_KIND_ENGINEERING,
                )
                return
            if status == "expired":
                conclude("expired", f"Deadline reached during readonly local retry for {current}")
                return
            if status == "local_retry":
                if expired:
                    conclude("expired", f"Deadline reached during readonly local retry for {current}")
                return
            if status in {"running", "recovery_pending"}:
                return
        # From this point onward (scientific progression / dispatching new work), require live direction binding.
        try:
            controller.check_direction(state)
        except (OSError, ValueError) as exc:
            raise OriginUnavailable(f"Waiting for confirmed direction rebind: {exc}") from exc

        if state.get("planning_terminal"):
            decision = state["planning_terminal"]["continuation"]
            conclude("stopped" if decision["decision"] == "stop" else "review",
                     "本轮规划未派实验。" + decision["reason"],
                     review_kind=(None if decision["decision"] == "stop" else REVIEW_KIND_SCIENTIFIC))
            return
        if current:
            rec = state["requests"][current]
            bridge = controller.bridge.state()
            row = bridge.get("by_request_key", {}).get(current, {})
            status = row.get("status")
            if status == "done":
                if rec["role"] == "execution":
                    try:
                        controller.collect(topic)
                    except ResourceCostMismatch as exc:
                        conclude("review", str(exc), review_kind=REVIEW_KIND_ENGINEERING)
                        return
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                        job = bridge.get("jobs", {}).get(row.get("primary_mail"), {})
                        if not job.get("resume_mode"):
                            raise
                        raise OriginUnavailable(f"Original recovered execution receipt is still unresolved: {exc}") from exc
                elif rec["role"] == "accept":
                    controller.accept(topic)
                elif stopped(area, topic):
                    conclude("stopped", "A registered stop prevents signing the pending plan")
                    return
                else:
                    controller.sign(topic)
                return advance(controller, topic, enqueue)
            if stopped(area, topic) and rec["role"] != "accept":
                conclude("stopped", "A registered stop prevents the pending request from starting")
            elif expired:
                conclude("expired", f"Deadline reached before dispatching {current}")
            elif status in {None, "retry"}:
                enqueue(controller, area, state, rec)
            else:
                raise ValueError(f"unexpected Bridge state for {current}: {status}")
            return

        strategy = controller.strategy(topic)
        if batch:
            if expired:
                conclude("expired", "Handoff deadline reached after the last original execution attempt")
                return
            pause = bool(strategy["triggers"] or strategy["stopped"])
            ready = next((item for item, slot in batch["items"].items() if slot["status"] == "ready"), None)
            if ready and not pause:
                controller.execution_request(topic, ready, due)
            else:
                controller.acceptance_request(topic, due, close_unstarted=pause)
            return advance(controller, topic, enqueue)

        if strategy["stopped"]:
            conclude("stopped", "Registered strategic stop")
        elif strategy["triggers"]:
            signals = strategy["triggers"].values()
            rules = sorted({signal["rule"] for signal in signals})
            lead = min(signals, key=lambda signal: signal["rule"])
            conclude("review", "战略复评 " + ", ".join(rules) + "。" + lead["finding"][:500],
                     review_kind=REVIEW_KIND_SCIENTIFIC)
        elif expired:
            conclude("expired", "Handoff deadline reached")
        else:
            last = state["history"][-1]
            continuation = last["continuation"]
            if continuation["decision"] != "continue":
                conclude("completed" if continuation["decision"] == "stop" else "review",
                         continuation["reason"],
                         review_kind=(None if continuation["decision"] == "stop" else REVIEW_KIND_SCIENTIFIC))
                return
            acceptance = read_object(evidence(controller.repository, last["acceptance"], [area]))
            opportunities = merge_acceptance_opportunities(last["prepare"]["science"]["opportunities"],
                                                             acceptance["opportunities"])
            if not any(entry["state"] == "open" for entry in opportunities.values()):
                conclude("completed", "Accepted evidence leaves no open research opportunity")
                return
            cap = effective_budget(state, area=area, repository=controller.repository)
            if not any(state["spent"][key] < cap[key] for key in RESOURCES):
                conclude("review", "Authorized resource budget exhausted; open opportunity awaits manager G amend-budget",
                         review_kind=REVIEW_KIND_SCIENTIFIC)
                return
            manager_closed_to_accept = _is_manager_closed_to_accept_handoff(state, last.get("event"))
            if not manager_closed_to_accept and not _batch_has_verified_science(last, controller=controller, area=area):
                try:
                    can_retry = can_retry_engineering(controller, state)
                except ResourceCostMismatch as exc:
                    conclude("review", str(exc), review_kind=REVIEW_KIND_ENGINEERING)
                    return
                if not can_retry:
                    conclude("review", "Engineering repair is exhausted or circuit-breaker tripped; awaiting scientific decision",
                             review_kind=REVIEW_KIND_SCIENTIFIC)
                    return
            research = dict(authority["research"])
            stage = continuation["stage"] or state["accepted"]["research_stage"]
            if stage is not None:
                research["stage"] = stage
            amendment = authority.get("protocol_amendment")
            if amendment is None:
                amendment = state.get("active_protocol_amendment")
            controller.plan_request(
                topic, research, due,
                extra_evidence=authority.get("extra_evidence"),
                protocol_amendment=amendment,
            )
            return advance(controller, topic, enqueue)
    except OriginUnavailable:
        raise
    except subprocess.TimeoutExpired as exc:
        raise OriginUnavailable(f"Transient subprocess timeout while advancing {topic}: {exc}") from exc
    except (ValueError, RuntimeError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        if (area / RESULT).exists():
            raise
        conclude("review", str(exc), review_kind=REVIEW_KIND_SCIENTIFIC)


def controller_for(host, cfg):
    from general import Controller
    from general_bridge import Bridge
    from general_store import RUNTIME_REL

    repo = Path(cfg["repo"]).resolve()
    runtime_rel = getattr(host, "GENERAL_RUNTIME_DIR", getattr(host, "GENERAL_CONTROLLER_DIR", RUNTIME_REL))
    return Controller(repo / runtime_rel, repository=repo, bridge=Bridge(repo, host=host, configuration=cfg), local=True)
