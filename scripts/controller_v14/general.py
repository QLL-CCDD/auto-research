"""One-shot coordination for an already registered NV research topic."""

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from types import SimpleNamespace

from general_bridge import (
    Bridge, EXECUTION_ROUTE, HARVEST_INFRA_STATUSES, MOTHER_PLAN,
    _extract_attempt_wall_bounds, _extract_harvest_wall_seconds, _validate_harvest_cpu_seconds,
    is_valid_science_harvest_status, request_bytes,
)
from general_store import (
    CODE_REL, atomic, direction, encoded, evidence, find_repo_root, immutable, ledger_record, lock,
    runtime_root, scoped,
)
import plan_gate
import plan_science
import plan_strategy
from plan_gate import read_object
from plan_science import description, fields, identifier, reference_list, text
from plan_strategy import digest, fingerprint, number


CODE_DIR = Path(__file__).resolve().parent
M = runtime_root(CODE_DIR)
_UNSET = object()
SUBJECT = {"idea", "hypothesis_id", "original_endpoint", "target", "scope", "mechanism", "comparator"}
RESOURCES = ("gpu_hours", "cpu_seconds")
PACK = {"schema_version", "topic", "direction", "direction_session", "owner", "experiment_dir",
        "subject", "budget", "authorization", "independent_review", "scope", "novelty", "evidence", "initial_request"}
OPTIONAL_PACK = {"acceptance_thesis"}
THESIS_FIELDS = {"claim", "hero_concept", "key_evidence", "stop_for_paper"}
RESULT_OUTCOMES = {"completed", "not_run", "infrastructure"}
EARLY = re.compile(r"\bstage[- ]?0a\b", re.I)
SCIENCE_GUIDANCE = {
    "plan": (
        "从原 Idea 问题和文章关键证据反推，复用已验收实收，挑最能改变判断的缺口。",
        "预言目标现象；写出最强竞争解释在何条件下给出不同结果、论文主图表应呈现什么差异。",
        "用同等信息、同成本的强简单基线，联看机制量、原终点和代价。独立留出与同一分母保持可比。",
        "选最小可改变下一步决策的实验。微调和补图只有可能改变判断才排入；普通工程问题交 Astra High 执行端。",
    ),
    "accept": (
        "用真实实收对照预言、最强替代解释和同成本强基线。联看机制量、原终点、代价及最差切片。",
        "分别写出支持、反驳和未决。区分方法、实现载体、原科学问题及工程故障。",
        "用已获证据决定收口或继续。说明新实验的可能结果能改变哪项判断，证据足以支撑文章主张就收口。",
    ),
}
SCIENCE_INLINE = {
    "plan": "从原 Idea 和文章关键证据反推。定最能改变判断的缺口、目标现象与竞争解释的分叉、主图表差异，按同信息同成本强简单基线联看机制、原终点、代价。",
    "accept": "对照预言、最强替代解释和真实证据，分清支持、反驳、未决及工程故障。写清继续能改变哪项判断，证据够则收口。",
}


def verify_budget_amendments(area, repository, state):
    """Verify full immutable budget amendment chain against archived originals and current registration."""
    amendments = state.get("budget_amendments") or []
    cur_budget = {key: state["pack"]["budget"][key] for key in RESOURCES}
    directory = scoped(repository, state["pack"]["experiment_dir"])
    scope = read_object(evidence(repository, state["pack"]["scope"], [directory]))
    cur_cap = float(scope["plan"]["cost_cap"])
    prev_sha = None
    for idx, entry in enumerate(amendments, start=1):
        if entry.get("seq") != idx:
            raise ValueError(f"budget amendment chain sequence gap at {idx}")
        if entry.get("previous_amendment_sha256") != prev_sha:
            raise ValueError(f"budget amendment chain previous_amendment_sha256 mismatch at seq={idx}")
        rec = entry.get("record") or {}
        if not description(rec, {"path", "sha256"}):
            raise ValueError(f"budget amendment chain missing record pointer at seq={idx}")
        arch = area / "budget_amendments" / f"b{idx:02d}.json"
        if not arch.is_file():
            # Compatibility for pre-fixed-name archive bXX_<sha>.json
            alt = area / "budget_amendments" / f"b{idx:02d}_{rec['sha256'][:8]}.json"
            if not alt.is_file():
                raise ValueError(f"missing archived budget amendment original for seq={idx}")
            arch = alt
        archived = read_object(arch.read_bytes())
        if (archived.get("seq") != idx
                or archived.get("record", {}).get("sha256") != rec["sha256"]
                or archived.get("previous_budget") != cur_budget
                or archived.get("new_budget") != entry.get("new_budget")):
            raise ValueError(f"archived budget amendment mismatch at seq={idx}")
        new_b = resources(entry["new_budget"])
        if any(new_b[k] < cur_budget[k] for k in RESOURCES):
            raise ValueError(f"non-monotonic budget amendment at seq={idx}")
        sc = entry.get("scope_cost_cap_amendment")
        if sc is not None:
            if not isinstance(sc, dict) or not number(sc.get("new_cost_cap")) or float(sc["new_cost_cap"]) < cur_cap:
                raise ValueError(f"invalid scope_cost_cap_amendment in chain at seq={idx}")
            cur_cap = float(sc["new_cost_cap"])
        if new_b["gpu_hours"] > cur_cap:
            raise ValueError(f"budget amendment seq={idx} exceeds effective scope cost_cap")
        cur_budget = new_b
        prev_sha = rec["sha256"]
    return cur_budget, cur_cap


def effective_budget(state, *, area=None, repository=None):
    """Return active cumulative topic budget, verifying full immutable chain when area/repository are given."""
    if area is not None and repository is not None and state.get("budget_amendments"):
        cur_budget, _ = verify_budget_amendments(area, repository, state)
        return cur_budget
    amendments = state.get("budget_amendments") or []
    base = amendments[-1]["new_budget"] if amendments else state["pack"]["budget"]
    return {key: base[key] for key in RESOURCES}


def effective_cost_cap(repository, state, *, area=None):
    """Return active scope plan.cost_cap, verifying full immutable chain when area is given."""
    if area is not None and state.get("budget_amendments"):
        _, cur_cap = verify_budget_amendments(area, repository, state)
        return cur_cap
    for row in reversed(state.get("budget_amendments") or []):
        sc = row.get("scope_cost_cap_amendment")
        if isinstance(sc, dict) and number(sc.get("new_cost_cap")):
            return float(sc["new_cost_cap"])
    directory = scoped(repository, state["pack"]["experiment_dir"])
    scope = read_object(evidence(repository, state["pack"]["scope"], [directory]))
    return float(scope["plan"]["cost_cap"])


def thesis_summary(value, *, max_bytes: int | None = None):
    if isinstance(value, str):
        if not text(value):
            raise ValueError("acceptance_thesis must be a non-empty string or structured mapping")
        flat = " ".join(value.split())
    elif isinstance(value, dict) and value and value.keys() <= THESIS_FIELDS and text(value.get("claim")):
        if any(not text(v) for v in value.values()):
            raise ValueError("acceptance_thesis fields must be non-empty strings")
        # Priority order: claim -> key_evidence -> stop_for_paper -> hero_concept
        parts = [value["claim"].strip()]
        if value.get("key_evidence"):
            parts.append(f"核心证据：{value['key_evidence'].strip()}")
        if value.get("stop_for_paper"):
            parts.append(f"收口标准：{value['stop_for_paper'].strip()}")
        if value.get("hero_concept"):
            parts.append(f"概念：{value['hero_concept'].strip()}")
        flat = " ".join("；".join(parts).split())
    else:
        raise ValueError("acceptance_thesis must be a non-empty string or mapping with claim and optional hero_concept/key_evidence/stop_for_paper")
    # Prevent closing delimiter injection into [[THESIS_BG]]...[[/THESIS_BG]]
    flat = flat.replace("[[THESIS_BG]]", "").replace("[[/THESIS_BG]]", "").strip()
    if max_bytes is None:
        return flat
    if max_bytes <= 0:
        return ""
    raw = flat.encode("utf-8")
    if len(raw) <= max_bytes:
        return flat
    suffix = "..."
    limit = max(0, max_bytes - len(suffix))
    out = raw[:limit].decode("utf-8", errors="ignore").rstrip()
    return (out + suffix) if out else ""


def resources(value):
    if not fields(value, set(RESOURCES)) or any(not number(value[k]) or value[k] < 0 for k in RESOURCES):
        raise ValueError("resource budgets require finite nonnegative gpu_hours and cpu_seconds")
    return value


def add_costs(*values):
    return {key: sum(value[key] for value in values) for key in RESOURCES}


def exceeds(value, cap):
    return any(value[key] > cap[key] + 1e-9 for key in RESOURCES)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pointer(repo, path):
    return dict(path=path.relative_to(repo).as_posix(), sha256=digest(path.read_bytes()))


def planning_fields(packet, reply, subject):
    plan, strategy = reply["plan"], reply["strategy"]
    if not isinstance(plan, dict) or not isinstance(strategy, dict):
        raise ValueError("planning reply must provide plan and strategy objects")
    if packet.get("planning_route") == MOTHER_PLAN:
        frozen_plan = {
            **packet["binding"], "schema_version": 2,
            "hypothesis_id": subject["hypothesis_id"], "hypothesis": subject["mechanism"],
            "original_endpoint": subject["original_endpoint"],
        }
        frozen_strategy = {
            "schema_version": 1, **{key: packet["binding"][key] for key in ("code", "plan_id", "generation", "hub")},
            "subject": packet["research"]["subject"], "research": packet["research"]["research"],
            "closeout": packet["prior_closeout"],
        }
        if "decision" in packet["research"]:
            frozen_strategy["decision"] = packet["research"]["decision"]
        for value, frozen in ((plan, frozen_plan), (strategy, frozen_strategy)):
            for key, expected in frozen.items():
                if key in value and encoded(value[key]) != encoded(expected):
                    raise ValueError(f"HUB plan changed frozen planning field {key}")
        plan, strategy = {**plan, **frozen_plan}, {**strategy, **frozen_strategy}
    if any(plan.get(key) != value for key, value in packet["binding"].items()):
        raise ValueError("HUB plan changed a frozen identity, evidence key or acceptance anchor")
    if plan.get("schema_version") != 2 or plan.get("original_endpoint") != subject["original_endpoint"]:
        raise ValueError("HUB plan must keep schema v2 and the frozen original endpoint")
    if (strategy.get("subject") != packet["research"]["subject"]
            or strategy.get("research") != packet["research"]["research"]
            or ("decision" in packet["research"] and strategy.get("decision") != packet["research"]["decision"])
            or strategy.get("closeout") != packet["prior_closeout"]):
        raise ValueError("HUB reply substituted research, recovery authorization, or predecessor closeout")
    return plan, strategy


class Controller:
    def __init__(self, root=M, *, repository=None, bridge=None, ledger=ledger_record, local=False):
        self.root = root.resolve()
        self.repository = (repository or find_repo_root(self.root)).resolve()
        self.bridge = bridge or Bridge(self.repository)
        self.ledger = ledger
        self.local = local

    def path(self, topic):
        direction(topic)
        path = self.root / "general" / topic
        if path.resolve() != path:
            raise ValueError("redirected general topic directory")
        return path

    @contextmanager
    def transaction(self, topic, *, creating=False, shared=False):
        path = self.path(topic)
        if not creating and not path.is_dir():
            raise ValueError("topic is not registered in the general controller")
        with lock(path / ".lock"):
            file = path / "state.json"
            if file.resolve() != file:
                raise ValueError("redirected topic state")
            if creating:
                if file.exists():
                    raise ValueError("topic already has its unique HUB and execution binding")
                state = {}
            else:
                state = read_object(file.read_bytes())
                if not shared and bool(state.get("local_handoff")) != self.local:
                    raise ValueError("this topic belongs to a different Bridge delivery path")
            yield path, state
            atomic(file, encoded(state))

    def status(self, topic):
        path = self.path(topic)
        state = read_object((path / "state.json").read_bytes())
        bridge = self.bridge.state().get("by_request_key", {})
        late = []
        for key, rec in state["requests"].items():
            if "replacement" not in rec:
                continue
            reply = (self.repository / rec["request"]).with_name("reply.json")
            if reply.is_file() and (reply.resolve() != reply or
                                    digest(reply.read_bytes()) != rec["replacement"]["observation"]["reply_sha256"]):
                late.append(key)
        result = {**state, "stopped": plan_strategy.stopped(path, topic),
                  "recorded_holds": plan_strategy.holds(path, topic, read_object),
                  "bridge_status": {key: bridge.get(key, {}).get("status") for key in state["requests"]},
                  "late_retired_replies": late}
        if state.get("local_handoff"):
            for key, name in (("local_result", "codex_result.json"), ("local_notification", "codex_result_delivery.json")):
                target = path / name
                if target.resolve() == target and target.is_file():
                    result[key] = read_object(target.read_bytes())
        return result

    @staticmethod
    def direction_session(state):
        return state["handoffs"][-1]["to"] if state["handoffs"] else state["pack"]["direction_session"]

    def check_direction(self, state):
        cid, _ = self.bridge.lane(state["pack"]["direction"])
        if cid != self.direction_session(state):
            raise ValueError("active Antigravity direction session changed; reconcile and rebind its original lane")

    def exclude_reviewers(self, state):
        pack = state["pack"]
        return (pack["direction"], pack["owner"], pack["direction_session"], state["executor"], state["hub"],
                *(entry["to"] for entry in state["handoffs"]))

    def check_ledger(self, pack):
        repo = self.repository
        directory = scoped(repo, pack["experiment_dir"])
        if (directory.parent != repo / "experiments" or not directory.is_dir()
                or (directory / "STOP_NOTE.md").exists()):
            raise ValueError("experiment must be a live, registered top-level experiment directory")
        row = self.ledger(repo, pack["topic"])
        label = str(row.get("status", "")).upper()
        level = str(row.get("evidence_level", "")).upper()
        artifacts = row.get("artifacts", [])
        if (row.get("id") != pack["topic"] or not label or not level
                or label.startswith("L0") or level.startswith("L0")
                or any(word in label for word in ("STOP", "FALSIFIED", "ARCHIV", "WITHDRAW", "PAUSE", "FREEZE"))
                or not isinstance(artifacts, list)
                or not any(isinstance(entry, str) and (
                    entry.replace("\\", "/") == pack["experiment_dir"]
                    or entry.replace("\\", "/").startswith(pack["experiment_dir"] + "/")) for entry in artifacts)):
            raise ValueError("ledger_cli does not verify an active affiliation with this exact experiment directory")
        return directory

    def check_pack(self, pack, topic, *, allow_legacy_owners=True):
        if (not isinstance(pack, dict) or not PACK <= pack.keys() <= (PACK | OPTIONAL_PACK)
                or type(pack["schema_version"]) is not int or pack["schema_version"] != 1
                or pack["topic"] != topic or pack["direction"] != direction(topic)
                or not all(text(pack[key]) for key in ("direction_session", "owner", "initial_request"))
                or not description(pack["subject"], SUBJECT) or pack["subject"]["idea"] != topic
                or not isinstance(pack["evidence"], list) or not pack["evidence"]):
            raise ValueError("incomplete scoped Antigravity handoff pack")
        if "acceptance_thesis" in pack:
            thesis_summary(pack["acceptance_thesis"])
        resources(pack["budget"])
        directory = self.check_ledger(pack)
        scope_file = pointer(self.repository, directory / "scope.json")["path"]
        novelty_file = pointer(self.repository, directory / "novelty_audit_log.json")["path"]
        if pack["scope"].get("path") != scope_file or pack["novelty"].get("path") != novelty_file:
            raise ValueError("handoff must use the registered experiment scope and novelty originals")
        scope = read_object(evidence(self.repository, pack["scope"], [directory]))
        novelty = read_object(evidence(self.repository, pack["novelty"], [directory]))
        subject = pack["subject"]
        brief, protocol = scope["brief"], scope["plan"]
        if (scope["id"] != topic or scope["lane"] != pack["direction"]
                or protocol["experiment"] != pack["experiment_dir"]
                or brief["science_question"] != subject["original_endpoint"]
                or not all(subject[key] in brief[name] for key, name in (
                    ("scope", "transfer_scope"), ("comparator", "baseline"), ("mechanism", "mechanism")))
                or subject["target"] not in protocol["axis"] or not number(protocol["cost_cap"])
                or pack["budget"]["gpu_hours"] > protocol["cost_cap"]):
            raise ValueError("actual scope does not bind this topic, directory, endpoints, comparator, and budget")
        entries = [row for row in novelty["entries"] if row.get("idea_id") == topic]
        latest = entries[-1] if entries else {}
        searchers = latest.get("searchers", [])
        distinct = {row["name"] for row in searchers if text(row.get("name")) and reference_list(row.get("queries"))}
        if (latest.get("verdict") not in {"GREEN", "YELLOW"} or latest.get("openreview_attribution_clean") is not True
                or len(distinct) < 2 or not latest.get("hits")):
            raise ValueError("same-topic audited novelty must be non-RED with two actual search routes")
        if any(pack["budget"].values()) or pack["authorization"] is not None:
            queue = self.bridge.state_path.parent
            proof = pack["authorization"]
            if not isinstance(proof, dict) or proof.get("path") != f"general_authorizations/{topic}.json":
                raise ValueError("nonzero budget requires the deployed manager/controller authorization original")
            owners = self.bridge.host.ar_mail.lane_owners(queue)
            legacy_map = (self.bridge.host.ar_mail.lane_legacy_owners(queue)
                          if (allow_legacy_owners and hasattr(self.bridge.host.ar_mail, "lane_legacy_owners")) else {})
            allowed_issuers = {"controller", "idea-manager"}
            if owners.get(pack["direction"]):
                allowed_issuers.add(owners[pack["direction"]])
            allowed_issuers.update(legacy_map.get(pack["direction"]) or ())
            granted = read_object(evidence(queue, proof, [queue / "general_authorizations"]))
            keys = ("topic", "direction", "direction_session", "owner", "experiment_dir", "subject", "budget", "scope")
            issuer = granted.get("issued_by")
            if (granted.get("status") != "APPROVED" or not text(granted.get("source"))
                    or issuer not in allowed_issuers
                    or not text(issuer) or issuer in {pack["owner"], pack["direction"], pack["direction_session"]}
                    or any(granted.get(key) != pack[key] for key in keys)):
                raise ValueError("original manager authorization does not bind this subject, owner, directory and budget")
        for ref in pack["evidence"]:
            evidence(self.repository, ref, [directory])
        if pack["independent_review"] is not None:
            evidence(self.repository, pack["independent_review"], [directory])
        return directory

    def register(self, pack):
        topic = pack.get("topic", "")
        self.check_pack(pack, topic, allow_legacy_owners=False)
        self.check_direction({"pack": pack, "handoffs": []})
        with self.transaction(topic, creating=True) as (path, state):
            immutable(path / "registration.json", encoded(pack))
            state.update(pack=pack, hub=f"codex-hub-{topic}", executor=f"codex-executor-{topic}",
                         generation=f"{topic}-1", sequence=0, requests={}, pending_plan=None,
                         pending_acceptance=None, batch=None, accepted=None, history=[], handoffs=[],
                         spent=dict.fromkeys(RESOURCES, 0))
        return {"topic": topic, "hub": state["hub"], "executor": state["executor"], "generation": state["generation"]}

    def handoff(self, topic, research, due, extra_evidence=None):
        from general_local import handoff
        return handoff(self, topic, research, due, extra_evidence=extra_evidence)

    def reopen_handoff(self, topic, research, due, record, extra_evidence=None, *, close_unstarted_to_accept=False):
        from general_local import reopen_handoff
        return reopen_handoff(
            self, topic, research, due, record,
            extra_evidence=extra_evidence,
            close_unstarted_to_accept=close_unstarted_to_accept,
        )

    def ops_recover(self, topic, due, reason, zero_side_effect_verified=False):
        from general_local import ops_recover
        return ops_recover(self, topic, due, reason, zero_side_effect_verified=zero_side_effect_verified)

    def arm(self, area, state, role, packet, due, contract=None):
        if plan_strategy.utc_stamp(due) <= datetime.now(timezone.utc):
            raise ValueError("Bridge request deadline expired")
        topic = state["pack"]["topic"]
        tracked_docs = self.repository / CODE_REL / "general_docs"
        docs_path = tracked_docs if tracked_docs.is_dir() else (self.root / "general_docs")
        docs_dir = docs_path.relative_to(self.repository).as_posix()
        if role in SCIENCE_GUIDANCE:
            subject = packet["research"]["subject"] if role == "plan" else state["pack"]["subject"]
            packet = {**packet, "scientific_design": {"subject": subject,
                      "guidance": SCIENCE_GUIDANCE[role], "reference": f"{docs_dir}/scientific_design.md"}}
        mother_plan = self.local and role == "plan"
        if mother_plan:
            if getattr(self.bridge.host, "GENERAL_MOTHER_PLAN", None) != MOTHER_PLAN:
                raise ValueError("reload the GPT Bridge host before issuing a mother-window plan")
            packet = {**packet, "planning_route": MOTHER_PLAN}
        serial = state["sequence"] + 1
        revision = fingerprint([packet, due, contract])[:10]
        rid = f"{topic}-general-{role}-{serial:04d}-{revision}"
        folder = area / "bridge" / rid
        inputs = folder / "input.json"
        raw = encoded({**packet, "request_id": rid, "role": role})
        immutable(inputs, raw)
        sha = digest(raw)
        refs = [pointer(self.repository, inputs)["path"]] + packet.get("bridge_evidence", [])
        meta = {"id": rid, "kind": "analyze", "topic": topic, "from": state["pack"]["direction"],
                "evidence": refs, "budget_gpuh": 0, "due": due, "allow_gpu": False, "allow_write": False}
        if self.local:
            meta["local_handoff"] = state["local_handoff"]
        if role == "accept":
            meta.update(kind="cross_check", executor=state["executor"])
            if self.local:
                meta["fresh_thread"] = True
        if mother_plan:
            meta["planning_route"] = MOTHER_PLAN
        if contract:
            meta.update(contract)
        if mother_plan:
            body = (
                f"本题实验母窗规划。当前 input.json 和原件优先于会话历史。packet_sha256={sha} 供宿主核验。"
                "回执 summary 一句话。general 包含 plan、strategy、execution，或只交 continuation。"
                "plan 填本轮科学阶段、任务和对照。strategy 填 signals、opportunities 及仅在未冻结时填 decision。"
                "身份、原假设与终点、调研、前次验收及已有决策由宿主和控制器绑定。"
                "execution 仅列 ready 项，含 kind、stage、budget{gpu_hours,cpu_seconds}、"
                "independent_review（或 null）和可选 task_mode。"
            )
        elif role == "plan":
            body = (
                f"独立母窗规划。读 input.json 和必要原件，沿用原终点、授权、预算、同信息强基线与留出。"
                f"回执 summary 一句话，general 包含 role=plan、packet_sha256={sha}、"
                "plan=完整已有 v2 清单，strategy=完整战略文件，execution=仅 ready 项的执行合同映射。"
                "每项执行合同包含 kind、stage、budget{gpu_hours,cpu_seconds}、independent_review（或 null），"
                "可按有据授权写 task_mode=run_only|code_edit|debug|script_repro。"
                "plan.tasks[*].purpose 仅限 mainline|confirm|alternative|countercheck|recheck|correction|auxiliary|writing_evidence"
                "（baseline_once 用 countercheck|recheck，首轮主线用 mainline）。"
                "沿用附件绑定和战略前置。仅交规划。"
            )
        elif role == "accept":
            body = (
                f"独立母窗验收。核本轮实收、独立分母、成本、最强反例和未测。回复 summary 一句话，"
                f"另带 general 对象 role=accept、packet_sha256={sha}、acceptance、closeout。"
                "acceptance 仅填写 evidence、opportunities、paths；closeout 填三维、versions、reviews、"
                "resources、goal_shift、evidence。事件和策略摘要由准入工具绑定。仅交验收。"
            )
        else:
            python_path = Path(sys.executable)
            if python_path.name.casefold() == "pythonw.exe" and python_path.with_name("python.exe").is_file():
                python_path = python_path.with_name("python.exe")
            python_exe = python_path.as_posix()
            python_cmd = f'"{python_exe}"' if " " in python_exe else python_exe
            tracked_cli = self.repository / CODE_REL / "general.py"
            cli_path = tracked_cli if tracked_cli.is_file() else (self.root / "general.py")
            command = (f'{python_cmd} -B -X utf8 "{cli_path.as_posix()}" start {topic}'
                       f" --request {rid} --attempt <本轮宿主的attempt_id>")
            body = (
                f"读 input.json 中的已签任务。投入前执行 {command}，成功后按 token 在隔离区执行。"
                "用卡沿原队列按请求键提交一次，使用队列进程组隔离和 --remote-timeout/--remote-cpu-limit 硬停。"
                "按原口径交原文件。summary 一句话，另带 general 对象 "
                f"role=execution、packet_sha256={sha}、token、outcome（completed|not_run|infrastructure）、"
                "artifacts[{path,sha256}]、cpu_seconds、findings。顶层 gpuh 如实填写。"
            )
        if packet.get("research_stage"):
            body = f"研究阶段 {packet['research_stage']}。 " + body
        if self.local:
            from general_local import INSTRUCTIONS
            body += " " + INSTRUCTIONS[role]
        if role in SCIENCE_INLINE:
            body = f"**科学设计** {SCIENCE_INLINE[role]} 详见 {docs_dir}/scientific_design.md。\n\n" + body
        body += f" 字段及样例见 {docs_dir}/contracts.md。"
        if packet.get("acceptance_thesis") is not None:
            if role == "plan":
                prefix = "冻结中稿主张背景（围绕此主张设计决定性实验与最强反例）："
            elif role == "accept":
                prefix = "冻结中稿主张背景（按实测核验支持、反驳或未决）："
            else:
                prefix = "冻结中稿主张背景（执行沿用签定协议和参数）："
            tail = "（完整主张见 input.json['acceptance_thesis']）"
            base_len = len(request_bytes(meta, body))
            wrapper_len = len(f"\n[[THESIS_BG]]{prefix}{tail}[[/THESIS_BG]]".encode("utf-8"))
            avail = 4096 - base_len - wrapper_len - 32
            if avail >= 24:
                summary = thesis_summary(packet["acceptance_thesis"], max_bytes=avail)
                body = f"{body}\n[[THESIS_BG]]{prefix}{summary}{tail}[[/THESIS_BG]]"
            else:
                short_note = "\n[[THESIS_BG]]完整中稿主张见 input.json['acceptance_thesis']。[[/THESIS_BG]]"
                if base_len + len(short_note.encode("utf-8")) <= 4096:
                    body = body + short_note
        request = folder / "request.md"
        immutable(request, request_bytes(meta, body))
        validated = self.bridge.inspect(request, state["pack"]["direction"], local=self.local)
        rec = {"id": rid, "role": role, "kind": meta["kind"], "topic": topic, "direction": meta["from"],
               "request": pointer(self.repository, request)["path"], "request_sha256": digest(request.read_bytes()),
               "packet": pointer(self.repository, inputs), "contract": validated,
               "evidence_digest": validated["evidence_digest"]}
        if self.local:
            rec["local_handoff"] = state["local_handoff"]
        state["requests"][rid] = rec
        state["sequence"] = serial
        return rec

    def previous(self, state):
        accepted = state["accepted"]
        return None if accepted is None else (accepted["event"], accepted["prepare"])

    def plan_request(self, topic, research, due, record=None, extra_evidence=None, protocol_amendment=None):
        with self.transaction(topic) as (area, state):
            return self.prepare_plan(
                area, state, topic, research, due, record, extra_evidence,
                protocol_amendment=protocol_amendment,
            )

    def validate_plan_inputs(self, state, research, extra_evidence=None):
        """Validate research subject/review/stage and extra_evidence scope without mutating state."""
        if (not isinstance(research, dict) or not {"subject", "research"} <= research.keys()
                or not research.keys() <= {"subject", "research", "decision", "stage"}):
            raise ValueError("research input requires the scoped subject and original research record")
        subject = research["subject"]
        original = state["pack"]["subject"]
        if (not description(subject, SUBJECT)
                or any(subject[key] != original[key] for key in
                       ("idea", "hypothesis_id", "original_endpoint", "target", "scope"))):
            raise ValueError("research subject escaped the authorized original question or scope")
        if plan_strategy.verify_review(self.repository, research["research"], subject,
                                       {"hypothesis": subject["mechanism"]}, read_object,
                                       exclude_reviewers=self.exclude_reviewers(state)) != "continue":
            requested = research.get("decision", {}).get("state")
            if requested != "baseline_once":
                raise ValueError("a baseline-only external conclusion requires the matching bounded decision")
        predecessor = state["accepted"]
        base = predecessor["closeout"]["versions"] if predecessor else []
        previous_stage = (predecessor["research_stage"] if predecessor else
                          "Stage-0a" if EARLY.search(state["pack"]["initial_request"]) else None)
        research_stage = research.get("stage", previous_stage)
        if research_stage is not None and (not text(research_stage) or "\n" in research_stage or len(research_stage) > 80):
            raise ValueError("invalid research-stage label")
        if previous_stage and EARLY.search(previous_stage) and not (research_stage and EARLY.search(research_stage)):
            if not any(row["kind"] == "research" and row["stage_complete"] and EARLY.search(row["stage"])
                       for row in base):
                raise ValueError("Stage-0a quota and scope remain until an accepted Stage-0a closure")
        if extra_evidence:
            exp_root = scoped(self.repository, state["pack"]["experiment_dir"]).resolve()
            repo_root = self.repository.resolve()
            for raw_ev in extra_evidence:
                if not text(raw_ev):
                    raise ValueError("extra_evidence entries must be non-empty file paths")
                cand = Path(raw_ev)
                if not cand.is_absolute():
                    cand = repo_root / cand
                resolved = cand.resolve()
                if not resolved.is_file():
                    raise ValueError(f"extra_evidence file does not exist: {raw_ev}")
                if cand.is_symlink():
                    raise ValueError(f"extra_evidence must not be a symlink: {raw_ev}")
                try:
                    resolved.relative_to(exp_root)
                except ValueError:
                    raise ValueError(
                        f"extra_evidence must stay inside topic experiment_dir ({state['pack']['experiment_dir']}): {raw_ev}"
                    ) from None
        return research_stage

    def prepare_plan(self, area, state, topic, research, due, record=None, extra_evidence=None,
                     override_contract=None, protocol_amendment=None):
        if state["batch"] is not None:
            raise ValueError("close and accept the current batch before requesting a successor")
        if state["pending_plan"] is not None:
            return state["requests"][state["pending_plan"]]
        self.check_pack(state["pack"], topic)
        self.check_direction(state)
        predecessor = state["accepted"]
        base = predecessor["closeout"]["versions"] if predecessor else []
        research_stage = self.validate_plan_inputs(state, research, extra_evidence=extra_evidence)
        replaces_rejected = None
        replaces_not_run_event = None
        cap_approval = None
        if record is not None:
            if not (research_stage and EARLY.search(research_stage)):
                raise ValueError("plan-request override record applies only to Stage-0a replanning")
            queue = self.bridge.state_path.parent
            active, manager = self.bridge.lane(state["pack"]["direction"])
            rejected_plans = [r for r in state["requests"].values()
                              if r["role"] == "plan" and r.get("rejection") and not r.get("replacement")]
            pred_acceptance = None
            if predecessor is not None and isinstance(predecessor.get("acceptance"), dict):
                acc_path = area / "plans" / "acceptance" / (predecessor["event"] + ".json")
                if acc_path.is_file():
                    acc_raw = acc_path.read_bytes()
                    if digest(acc_raw) != predecessor["acceptance"].get("sha256"):
                        raise ValueError("accepted research evidence changed")
                    pred_acceptance = read_object(acc_raw)
            pred_paths = pred_acceptance.get("paths") if isinstance(pred_acceptance, dict) else None
            budget_cap = effective_budget(state)
            has_budget_left = (not exceeds(state["spent"], budget_cap)
                               and (budget_cap.get("gpu_hours", 0) <= 0
                                    or state["spent"].get("gpu_hours", 0) < budget_cap["gpu_hours"]))
            pred_versions = ((predecessor.get("closeout") or {}).get("versions") or []) if predecessor is not None else []
            not_run_closed = (
                predecessor is not None
                and has_budget_left
                and bool(pred_paths)
                and all(isinstance(outcome, dict) and outcome.get("impact") == "not_run"
                        for outcome in pred_paths.values())
                and all(isinstance(row, dict) and row.get("kind") in {"not_run", "infrastructure"}
                        for row in pred_versions)
            )
            if not_run_closed and description(record, {"path", "sha256"}) and record["path"] == f"general_recoveries/{topic}/{predecessor['event']}.json":
                approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
                issuer = approval.get("issued_by")
                if (approval.get("status") != "APPROVED"
                        or issuer not in {manager, "controller", "idea-manager"}
                        or not text(issuer) or issuer in {active, state["pack"]["owner"], state["executor"], state["hub"]}
                        or approval.get("override_analyze_cap") is not True
                        or any(approval.get(key) != value for key, value in {
                            "topic": topic, "event": predecessor["event"], "role": "plan",
                            "generation": state["generation"],
                            "acceptance_sha256": predecessor["acceptance"]["sha256"],
                            "direction_session": active,
                        }.items())
                        or not text(approval.get("source")) or not text(approval.get("unavailable"))):
                    raise ValueError("manager approval does not authorize Stage-0a replanning for this 0-GPU not_run batch")
                override_contract = {"override_analyze_cap": True}
                replaces_not_run_event = predecessor["event"]
                cap_approval = {"authority": record, "approval": approval, "at": timestamp()}
            else:
                if not rejected_plans:
                    raise ValueError("plan-request override requires a reconciled rejected planning request or 0-GPU not_run accepted batch")
                prior_rejected = rejected_plans[-1]
                prior_id = prior_rejected["id"]
                approved_path = f"general_recoveries/{topic}/{prior_id}.json"
                if not description(record, {"path", "sha256"}) or record["path"] != approved_path:
                    raise ValueError("plan-request override must reference the original deployed manager approval")
                approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
                issuer = approval.get("issued_by")
                if (approval.get("status") != "APPROVED"
                        or issuer not in {manager, "controller", "idea-manager"}
                        or not text(issuer) or issuer in {active, state["pack"]["owner"], state["executor"], state["hub"]}
                        or approval.get("override_analyze_cap") is not True
                        or any(approval.get(key) != value for key, value in {
                            "topic": topic, "request": prior_id, "role": "plan", "generation": state["generation"],
                            "request_sha256": prior_rejected["request_sha256"], "direction_session": active,
                        }.items())
                        or not text(approval.get("source")) or not text(approval.get("unavailable"))):
                    raise ValueError("manager approval does not authorize Stage-0a replanning for this rejected request")
                override_contract = {"override_analyze_cap": True}
                replaces_rejected = prior_id
                cap_approval = {"authority": record, "approval": approval, "at": timestamp()}
        version = max((int(row["version"][1:]) for row in base), default=len(state["history"]) + 1)
        event_seed = encoded([topic, state["generation"], state["sequence"], research,
                              predecessor["acceptance"] if predecessor else None])
        binding = dict(
            code=topic, idea=topic, hub=state["hub"], owner=state["executor"], generation=state["generation"],
            plan_id=f"{topic}-plan-{state['sequence'] + 1:04d}",
            evidence_key=f"{topic}-v{version}-{digest(event_seed)[:16]}",
            previous_acceptance=predecessor["acceptance"] if predecessor else None)
        bridge_ev = [ref["path"] for ref in state["pack"]["evidence"]]
        extra_refs = []
        if extra_evidence:
            exp_root = scoped(self.repository, state["pack"]["experiment_dir"]).resolve()
            repo_root = self.repository.resolve()
            seen_ev = set(bridge_ev)
            for raw_ev in extra_evidence:
                if not text(raw_ev):
                    raise ValueError("extra_evidence entries must be non-empty file paths")
                cand = Path(raw_ev)
                if not cand.is_absolute():
                    cand = repo_root / cand
                resolved = cand.resolve()
                if not resolved.is_file():
                    raise ValueError(f"extra_evidence file does not exist: {raw_ev}")
                if cand.is_symlink():
                    raise ValueError(f"extra_evidence must not be a symlink: {raw_ev}")
                try:
                    resolved.relative_to(exp_root)
                except ValueError:
                    raise ValueError(
                        f"extra_evidence must stay inside topic experiment_dir ({state['pack']['experiment_dir']}): {raw_ev}"
                    ) from None
                rel_ev = resolved.relative_to(repo_root).as_posix()
                if rel_ev not in seen_ev:
                    seen_ev.add(rel_ev)
                    bridge_ev.append(rel_ev)
                    extra_refs.append({"path": rel_ev, "sha256": digest(resolved.read_bytes())})
        cap = effective_budget(state, area=area, repository=self.repository)
        packet = {"binding": binding, "research": research, "registration": state["pack"],
                  "effective_budget": cap,
                  "research_stage": research_stage,
                  "remaining": {key: cap[key] - state["spent"][key] for key in RESOURCES},
                  "prior_closeout": predecessor["closeout"] if predecessor else None,
                  "prior_science": predecessor["prepare"]["science"] if predecessor else None,
                  "holds": plan_strategy.holds(area, topic, read_object),
                  "bridge_evidence": bridge_ev}
        if state.get("budget_amendments"):
            packet["budget_amendment_sha256"] = state["budget_amendments"][-1]["record"]["sha256"]
        if self.local and predecessor:
            last = state["history"][-1]
            packet["prior_batch"] = {key: last[key] for key in ("acceptance", "receipt", "items", "continuation")}
        if extra_refs:
            packet["extra_evidence"] = extra_refs
        if protocol_amendment is None:
            protocol_amendment = state.get("active_protocol_amendment")
        if protocol_amendment is not None:
            packet["protocol_amendment"] = protocol_amendment
        if "acceptance_thesis" in state["pack"]:
            packet["acceptance_thesis"] = state["pack"]["acceptance_thesis"]
        request = self.arm(area, state, "plan", packet, due, override_contract)
        if replaces_rejected is not None:
            request["replaces_rejected"] = replaces_rejected
            request["analyze_cap_override"] = True
            request["cap_approval"] = cap_approval
        elif replaces_not_run_event is not None:
            request["replaces_not_run_event"] = replaces_not_run_event
            request["analyze_cap_override"] = True
            request["cap_approval"] = cap_approval
        state["pending_plan"] = request["id"]
        return request

    def summary(self, area, rec, *, require_delivery=True):
        packet = read_object(evidence(self.repository, rec["packet"], [area]))
        summary, reply, path = self.bridge.reply(rec, require_delivery=require_delivery)
        if "general" in reply:
            summary = reply["general"]
        if (not isinstance(summary, dict) or summary.get("role") != rec["role"]
                or summary.get("packet_sha256") != rec["packet"]["sha256"]):
            raise ValueError("full Bridge reply does not bind this research packet and role")
        return packet, summary, reply, pointer(self.repository, path)

    def dispatch(self, topic, request_id):
        with self.transaction(topic) as (area, state):
            pack = state["pack"]
            session = os.environ.get("AUTO_RESEARCH_DIRECTION_SESSION") or os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            if (os.environ.get("AUTO_RESEARCH_MODE") != "explore"
                    or os.environ.get("AUTO_RESEARCH_DIRECTION") != pack["direction"]
                    or session != self.direction_session(state)):
                raise ValueError("dispatch must run inside the bound Antigravity direction in explore mode")
            self.check_direction(state)
            rec = state["requests"].get(request_id)
            if rec is None or rec.get("rejection"):
                raise ValueError("request is missing or already rejected")
            if rec.get("supersedes") and plan_strategy.stopped(area, topic):
                raise ValueError("topic stopped before read-only recovery dispatch")
            if rec["role"] == "plan":
                if state["pending_plan"] != request_id or plan_strategy.stopped(area, topic):
                    raise ValueError("no current strategic planning dispatch")
                self.check_pack(pack, topic)
                packet = read_object(evidence(self.repository, rec["packet"], [area]))
                if rec.get("analyze_cap_override"):
                    queue = self.bridge.state_path.parent
                    if rec.get("supersedes"):
                        retired = state["requests"][rec["supersedes"]]
                        approval = retired["replacement"]
                        evidence(queue, approval["authority"], [queue / "general_recoveries"])
                        expected_counted = approval["observation"]["counted_analyzes"]
                        if (approval["request"] != request_id or approval["approval"].get("override_analyze_cap") is not True
                                or retired["id"] not in expected_counted
                                or not set(expected_counted).issubset(set(state["requests"]))
                                or self.bridge.expired_readonly(
                                    retired, allow_terminal_done=bool(approval.get("invalid_receipt_reason"))
                                )["counted_analyzes"] != expected_counted):
                            raise ValueError("Stage-0a quota exception no longer applies to this exact replacement")
                    elif rec.get("replaces_rejected"):
                        retired = state["requests"][rec["replaces_rejected"]]
                        cap_approval = rec.get("cap_approval") or {}
                        evidence(queue, cap_approval["authority"], [queue / "general_recoveries"])
                        if (not retired.get("rejection")
                                or cap_approval.get("approval", {}).get("override_analyze_cap") is not True):
                            raise ValueError("Stage-0a quota exception no longer applies to this rejected plan replan")
                    elif rec.get("replaces_not_run_event"):
                        cap_approval = rec.get("cap_approval") or {}
                        evidence(queue, cap_approval["authority"], [queue / "general_recoveries"])
                        if ((state.get("accepted") or {}).get("event") != rec["replaces_not_run_event"]
                                or cap_approval.get("approval", {}).get("override_analyze_cap") is not True):
                            raise ValueError("Stage-0a quota exception no longer applies to this 0-GPU not_run replan")
                    else:
                        raise ValueError("Stage-0a quota exception lacks authorized provenance")
                research = packet["research"]
                plan_strategy.verify_review(
                    self.repository, research["research"], research["subject"],
                    {"hypothesis": research["subject"]["mechanism"]}, read_object,
                    exclude_reviewers=self.exclude_reviewers(state))
            elif rec["role"] == "accept":
                if state["pending_acceptance"] != request_id:
                    raise ValueError("no current acceptance dispatch")
            else:
                batch = state["batch"]
                selected = [] if batch is None else [item for item, slot in batch["items"].items()
                                                     if slot.get("request") == request_id and slot["status"] == "requested"]
                if len(selected) != 1:
                    raise ValueError("no current signed execution dispatch")
                self.active_item(area, state, selected[0])
                if rec["contract"]["allow_gpu"]:
                    self.bridge.ensure_gpu_available(topic, request_id)
            path = self.repository / rec["request"]
            if path.resolve() != path or digest(path.read_bytes()) != rec["request_sha256"]:
                raise ValueError("original Bridge request changed")
            if self.bridge.inspect(path, pack["direction"]) != rec["contract"]:
                raise ValueError("Bridge execution contract drifted before sending")
            parent = path.parent
            intent = parent / "dispatch-intent.json"
            if intent.resolve() != intent or os.path.lexists(intent) or rec.get("mail"):
                raise ValueError("dispatch already attempted; reconcile the original mailbox and host state")
            self.bridge.unused_delivery(rec)
            with intent.open("xb") as out:
                out.write(encoded(dict(request=request_id, request_sha256=rec["request_sha256"],
                                       sender=pack["direction"], session=session, to="gpt", time=timestamp())))
                out.flush()
                os.fsync(out.fileno())
            try:
                result = self.bridge.host.ar_mail.send(
                    pack["direction"], "gpt", f"[GPT委托][{rec['kind']}] {topic} {request_id}",
                    refs=[str(path)], push=False, qdir=self.bridge.state_path.parent)
            except Exception as exc:
                raise ValueError("dispatch result unknown; preserve intent and verify the original mailbox") from exc
            if result.get("to") != "gpt" or not text(result.get("id")):
                raise ValueError("dispatch result unknown; preserve intent and verify the original mailbox")
            mail = {"id": result["id"], "to": "gpt", "request": request_id}
            immutable(parent / "dispatch-receipt.json", encoded(mail))
            rec["mail"] = mail
            return mail

    def audit(self, topic, proof, state):
        if not fields(proof, {"evidence_version"}) or not text(proof["evidence_version"]):
            raise ValueError("confirmation requires independent PASS for this frozen evidence version")
        queue_path = self.bridge.state_path.parent / "review_queue.json"
        payload = read_object(queue_path.read_bytes())
        items = payload.get("items")
        if not isinstance(items, list):
            raise ValueError("original Bridge review queue is unavailable or invalid")
        matches = [self.bridge.host._match_auditor_pass_record(
            row, topic=topic, expected_version=proof["evidence_version"].strip(),
            disallowed_identities={name.casefold() for name in self.exclude_reviewers(state)},
            require_lock_verified=True)[0] for row in items]
        if not any(matches):
            raise ValueError("actual independent queue lacks a matching lock-verified auditor PASS")

    def execution_contracts(self, topic, state, plan, tasks, ready, contracts):
        if not fields(contracts, set(ready)):
            raise ValueError("each authorized ready item requires one exact execution contract")
        for item, contract in contracts.items():
            required = {"kind", "stage", "budget", "independent_review"}
            if (not isinstance(contract, dict) or contract.keys() not in (required, required | {"task_mode"})
                    or contract["kind"] not in ("validate", "branch_run")
                    or contract.get("task_mode", "run_only") not in ("run_only", "code_edit", "debug", "script_repro")
                    or contract["stage"] not in ("probe", "confirm")
                    or (contract["stage"] == "confirm") != (plan["stage"] == "confirmation"
                                                           and tasks[item]["purpose"] == "confirm")):
                raise ValueError("item execution contract does not match its signed stage and purpose")
            if not any(resources(contract["budget"]).values()):
                raise ValueError("zero execution budget permits read-only planning only")
            if contract["stage"] == "confirm":
                if contract.get("task_mode", "run_only") != "run_only":
                    raise ValueError("formal confirmation runs the frozen implementation")
                if contract["kind"] != "validate":
                    raise ValueError("formal confirmation must use Bridge validate")
                self.audit(topic, contract["independent_review"], state)
            elif contract["independent_review"] is not None:
                raise ValueError("formal PASS references apply to confirmation items")
        if exceeds(add_costs(state["spent"], *(record["budget"] for record in contracts.values())),
                   effective_budget(state, area=self.path(topic), repository=self.repository)):
            raise ValueError("signed batch exceeds cumulative topic resource budget")
        if self.local:
            from general_local import (
                MAX_ENG_SINGLE_GPUH, MAX_ENG_STREAK_GPUH, _GPUH_EPS, _engineering_sign_streak,
            )
            in_eng_streak, streak_gpuh = _engineering_sign_streak(state, controller=self, area=self.path(topic))
            if in_eng_streak:
                batch_gpu = sum(resources(record["budget"])["gpu_hours"] for record in contracts.values())
                if batch_gpu > MAX_ENG_SINGLE_GPUH + _GPUH_EPS:
                    raise ValueError(
                        f"engineering retry batch GPU budget ({batch_gpu:.4f} GPUh) exceeds "
                        f"single-batch circuit-breaker cap ({MAX_ENG_SINGLE_GPUH:.2f} GPUh)"
                    )
                if streak_gpuh + batch_gpu > MAX_ENG_STREAK_GPUH + _GPUH_EPS:
                    raise ValueError(
                        f"engineering retry cumulative GPU budget ({streak_gpuh:.4f} + {batch_gpu:.4f} GPUh) "
                        f"exceeds streak circuit-breaker cap ({MAX_ENG_STREAK_GPUH:.2f} GPUh)"
                    )

    def sign(self, topic):
        with self.transaction(topic) as (area, state):
            self.check_pack(state["pack"], topic)
            self.check_direction(state)
            rid = state["pending_plan"]
            if rid is None or state["batch"] is not None:
                raise ValueError("no unconsumed formal HUB planning request")
            packet, reply, host_reply, receipt = self.summary(area, state["requests"][rid])
            if (self.local and host_reply["verdict"] == "OK"
                    and fields(reply, {"role", "packet_sha256", "continuation"})):
                from general_local import validate_continuation
                decision = reply["continuation"]
                validate_continuation(decision)
                if decision["decision"] == "continue":
                    raise ValueError("a continuation without an executable plan must stop or request review")
                state["planning_terminal"] = {"request": rid, "receipt": receipt, "continuation": decision}
                state["pending_plan"] = None
                return state["planning_terminal"]
            if not fields(reply, {"role", "packet_sha256", "plan", "strategy", "execution"}):
                raise ValueError("planning reply lacks its exact plan, strategy and execution mapping")
            plan, strategy = planning_fields(packet, reply, state["pack"]["subject"])
            tasks = plan_gate.validate_plan(plan)
            ready = [item for item, task in tasks.items() if task["status"] == "ready"
                     and all(tasks[dep]["status"] == "done" for dep in task["prerequisites"])]
            if not ready:
                raise ValueError("HUB plan has no executable ready items")
            if self.local and isinstance(reply["execution"], dict):
                reply["execution"] = {
                    item: {"task_mode": "code_edit", **contract}
                    if isinstance(contract, dict) and contract.get("stage") == "probe" else contract
                    for item, contract in reply["execution"].items()
                }
            self.execution_contracts(topic, state, plan, tasks, ready, reply["execution"])
            prior = self.previous(state)
            science = plan_science.admit(plan, tasks, ready, prior, area / "plans" / "acceptance", read_object)
            candidate = area / "candidates" / f"{rid}.strategy.json"
            immutable(candidate, encoded(strategy))
            dataset = [entry["prepare"] for entry in state["history"]]
            strategy_gate = plan_gate.check_strategy(SimpleNamespace(M=area), plan, tasks, ready, dataset,
                                                    prior, repository=self.repository,
                                                    exclude_reviewers=self.exclude_reviewers(state), strategy_file=candidate)
            event = plan["evidence_key"]
            plan_file = area / "batches" / event / "plan.json"
            immutable(plan_file, encoded(plan))
            immutable(plan_file.parent / "strategy.json", encoded(strategy))
            atomic(area / "plans" / "strategy" / f"{topic}.json", encoded(strategy))
            prepare = dict(code=topic, owner=state["executor"], key=event, action="prepare",
                           plan_id=plan["plan_id"], plan_sha256=digest(plan_file.read_bytes()),
                           plan_stable_sha256=plan_gate.stable_sha256(plan), science=science, strategy=strategy_gate)
            state["batch"] = {"event": event, "prepare": prepare, "planning_receipt": receipt,
                              "research_stage": packet["research_stage"],
                              "plan": pointer(self.repository, plan_file),
                              "items": {item: {"contract": reply["execution"][item], "status": "ready"}
                                        for item in ready}}
            state["pending_plan"] = None
            return state["batch"]

    def active_item(self, area, state, item):
        batch = state["batch"]
        if batch is None or item not in batch["items"]:
            raise ValueError("item not authorized in the live signed batch")
        self.check_pack(state["pack"], state["pack"]["topic"])
        self.check_direction(state)
        plan = read_object(evidence(self.repository, batch["plan"], [area]))
        prepare = batch["prepare"]
        tasks = plan_gate.validate_plan(plan)
        if (plan_gate.stable_sha256(plan) != prepare["plan_stable_sha256"]
                or item not in prepare["science"]["authorized_items"]
                or (plan["hub"], plan["owner"], plan["generation"]) != (
                    state["hub"], state["executor"], state["generation"])):
            raise ValueError("signed item or unique binding changed")
        plan_gate.check_strategy(SimpleNamespace(M=area), plan, tasks, [item], [], delivered=prepare,
                                 repository=self.repository, exclude_reviewers=self.exclude_reviewers(state))
        if batch["items"][item]["contract"]["stage"] == "confirm":
            self.audit(state["pack"]["topic"], batch["items"][item]["contract"]["independent_review"], state)
        return batch, tasks[item], batch["items"][item]

    def execution_request(self, topic, item, due, record=None):
        with self.transaction(topic) as (area, state):
            batch, task, slot = self.active_item(area, state, item)
            if slot["status"] == "requested":
                return state["requests"][slot["request"]]
            if any(row["status"] in {"requested", "started"} for row in batch["items"].values()):
                raise ValueError("one execution request at a time; reconcile the original item first")
            replaces_rejected = None
            retry_approval = None
            if slot["status"] == "not_run" and record is not None:
                prior_id = slot.get("request")
                prior_rec = state["requests"].get(prior_id) if prior_id else None
                interrupted_ok = bool(prior_rec and prior_rec.get("interrupted_reconcile")
                                      and slot.get("zero_side_effect_reconciled") is True)
                if prior_rec is None or (not interrupted_ok and (not prior_rec.get("rejection") or not slot.get("receipt"))):
                    raise ValueError("execution retry requires a reconciled rejected execution request")
                prior_path = self.repository / prior_rec["request"]
                marker_path = prior_path.parent / "start.json"
                failure_path = prior_path.parent / "start-denied.json"
                denied = (marker_path.is_file() and failure_path.is_file()
                          and read_object(failure_path.read_bytes()).get("claim")
                          == read_object(marker_path.read_bytes()))
                if marker_path.exists() and not denied and not interrupted_ok:
                    raise ValueError("a claimed execution cannot be retried; reconcile its original result")
                queue = self.bridge.state_path.parent
                approved_path = f"general_recoveries/{topic}/{prior_id}.json"
                if not description(record, {"path", "sha256"}) or record["path"] != approved_path:
                    raise ValueError("execution retry must reference the original deployed manager approval")
                approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
                active, manager = self.bridge.lane(state["pack"]["direction"])
                issuer = approval.get("issued_by")
                if (approval.get("status") != "APPROVED"
                        or issuer not in {manager, "controller", "idea-manager"}
                        or not text(issuer) or issuer in {active, state["pack"]["owner"], state["executor"], state["hub"]}
                        or any(approval.get(key) != value for key, value in {
                            "topic": topic, "request": prior_id, "role": "execution", "generation": state["generation"],
                            "request_sha256": prior_rec["request_sha256"], "direction_session": active,
                        }.items())
                        or not text(approval.get("source")) or not text(approval.get("unavailable"))):
                    raise ValueError("manager approval does not authorize retrying this unstarted execution request")
                replaces_rejected = prior_id
                retry_approval = {"authority": record, "approval": approval, "at": timestamp()}
            elif slot["status"] != "ready":
                raise ValueError("one execution request at a time; reconcile the original item first")
            if getattr(self.bridge.host, "GENERAL_EXECUTION_ROUTE", None) != EXECUTION_ROUTE:
                raise ValueError("reload the GPT Bridge host before issuing this general execution request")
            contract = slot["contract"]
            budget = contract["budget"]
            experiment = scoped(self.repository, state["pack"]["experiment_dir"])
            workdir = experiment / "gpt-work" / f"{topic}-general-execution-{state['sequence'] + 1:04d}"
            if workdir.resolve() != workdir or workdir.exists():
                raise ValueError("isolated attempt work directory is redirected or already occupied")
            rel = workdir.relative_to(self.repository).as_posix()
            settings = dict(kind=contract["kind"], stage=contract["stage"], task_mode=contract.get("task_mode", "run_only"),
                            execution_route=EXECUTION_ROUTE,
                            budget_gpuh=budget["gpu_hours"], allow_gpu=budget["gpu_hours"] > 0,
                            allow_write=True, isolated_workdir=rel, allowed_dirs=[rel],
                            shared_budget_cap=effective_budget(state, area=area, repository=self.repository)["gpu_hours"],
                            executor=state["executor"], submitter_cid=state["pack"]["owner"])
            if contract["stage"] == "confirm":
                settings["evidence_version"] = contract["independent_review"]["evidence_version"]
            packet = {"event": batch["event"], "plan": batch["plan"], "task": task, "budget": budget,
                      "workdir": rel, "planning_receipt": batch["planning_receipt"],
                      "bridge_evidence": [batch["plan"]["path"], batch["planning_receipt"]["path"]]}
            if self.local:
                previous = state["history"][-1]["items"] if state["history"] else {}
                packet["prior_artifacts"] = [ref for rows in (previous, batch["items"])
                                             for row in rows.values() for ref in row.get("artifacts", [])]
            amendment = state.get("active_protocol_amendment")
            if amendment is None and self.local and (area / "codex_handoff.json").is_file():
                try:
                    amendment = read_object((area / "codex_handoff.json").read_bytes()).get("protocol_amendment")
                except (OSError, ValueError):
                    amendment = None
            if amendment is not None:
                packet["protocol_amendment"] = amendment
            if "acceptance_thesis" in state["pack"]:
                packet["acceptance_thesis"] = state["pack"]["acceptance_thesis"]
            rec = self.arm(area, state, "execution", packet, due, settings)
            if replaces_rejected is not None:
                rec["replaces_rejected"] = replaces_rejected
                rec["retry_approval"] = retry_approval
                history = list(slot.get("reconciled_attempts") or [])
                entry = {"request": replaces_rejected, "receipt": slot.get("receipt"),
                         "reason": slot.get("reason")}
                if slot.get("reconcile_authority"):
                    entry["reconcile_authority"] = slot.get("reconcile_authority")
                if slot.get("attempt"):
                    entry["attempt"] = slot.get("attempt")
                history.append(entry)
                slot["reconciled_attempts"] = history
                for stale in ("reason", "receipt", "attempt", "token_sha256",
                              "zero_side_effect_reconciled", "reconcile_authority"):
                    slot.pop(stale, None)
            slot.update(status="requested", request=rec["id"], workdir=rel)
            return rec

    def start(self, topic, request_id, attempt):
        with self.transaction(topic, shared=True) as (area, state):
            batch = state["batch"]
            if batch is None:
                raise ValueError("no signed batch for this execution receipt")
            selected = [(item, slot) for item, slot in batch["items"].items() if slot.get("request") == request_id]
            if len(selected) != 1 or selected[0][1]["status"] != "requested":
                raise ValueError("unknown, finished, or already claimed execution request")
            item, slot = selected[0]
            self.active_item(area, state, item)
            cap = effective_budget(state, area=area, repository=self.repository)
            if exceeds(add_costs(state["spent"], slot["contract"]["budget"]), cap):
                raise ValueError("cumulative topic budget cannot fund this item")
            rec = state["requests"][request_id]
            if rec.get("local_handoff"):
                from general_local import validate_binding
                validate_binding(self, area, state)
            request, _, actual = self.bridge.receipt(rec, "running", attempt=attempt)
            if slot["contract"]["budget"]["gpu_hours"] > 0:
                self.bridge.ensure_gpu_available(topic, request_id)
            workdir = scoped(self.repository, slot["workdir"])
            if workdir.exists():
                raise ValueError("isolated work directory already exists before a validated start")
            target = request.parent / "start.json"
            if target.resolve() != target:
                raise ValueError("redirected exclusive start file")
            token = secrets.token_urlsafe(24)
            token_hash = digest(token.encode())
            marker = {"topic": topic, "item": item, "event": batch["event"], "request": request_id,
                      "attempt": actual, "token_sha256": token_hash, "at": timestamp()}
            with target.open("xb") as stream:
                stream.write(encoded(marker))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                self.active_item(area, state, item)
                self.bridge.receipt(rec, "running", attempt=actual)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
                immutable(request.parent / "start-denied.json",
                          encoded({"claim": marker, "reason": str(exc), "time": timestamp()}))
                raise
            if rec.get("local_handoff"):
                attempt_dir = request.parent / "attempts" / actual
                if attempt_dir.resolve() != attempt_dir:
                    raise ValueError("redirected original attempt")
                identity = {"request": request_id, "attempt": actual}
                immutable(attempt_dir / "start-token.json", encoded({**identity, "token": token}))
                immutable(attempt_dir / "local-prep.json", encoded({
                    **identity, "schema_version": 1, "phase": "local_preparation",
                    "packet_sha256": rec["packet"]["sha256"], "token_sha256": token_hash,
                    "workdir": slot["workdir"],
                }))
            slot.update(status="started", attempt=actual, token_sha256=token_hash)
            return {"topic": topic, "item": item, "attempt": actual, "token": token, "workdir": slot["workdir"]}

    def collect(self, topic):
        with self.transaction(topic) as (area, state):
            batch = state["batch"]
            if batch is None:
                raise ValueError("no signed batch to collect")
            pending = [(item, slot) for item, slot in batch["items"].items() if slot["status"] == "started"]
            if len(pending) != 1:
                raise ValueError("no unique started request; status shows its original state")
            item, slot = pending[0]
            rec = state["requests"][slot["request"]]
            packet, returned, host_reply, receipt = self.summary(area, rec)
            if (not fields(returned, {"role", "packet_sha256", "token", "outcome", "artifacts",
                                      "cpu_seconds", "findings"})
                    or host_reply["attempt_id"] != slot["attempt"] or not text(returned["token"])
                    or digest(returned["token"].encode()) != slot["token_sha256"]
                    or returned["outcome"] not in RESULT_OUTCOMES or not reference_list(returned["findings"])
                    or not isinstance(returned["artifacts"], list) or not returned["artifacts"]
                    or packet["task"]["id"] != item or packet["event"] != batch["event"]):
                raise ValueError("result is not an actual scoped receipt for this unique started item")
            from general_bridge import ResourceCostMismatch
            raw_gpuh = host_reply.get("gpuh")
            raw_cpu = returned.get("cpu_seconds")
            if raw_gpuh is None:
                missing = ["gpuh", "cpu_seconds"] if raw_cpu is None else ["gpuh"]
                msg = (
                    f"{slot['request']}: execution receipt omitted {', '.join(missing)} (null); "
                    "cost marked unknown for engineering reconciliation"
                )
                self.bridge.mark_unknown_cost(slot["request"], msg)
                raise ResourceCostMismatch(msg)
            if raw_cpu is None:
                gpu_only = resources(dict(gpu_hours=raw_gpuh, cpu_seconds=0))
                preserve_known_gpu = gpu_only["gpu_hours"] > 0.0
                try:
                    self.bridge.verify_collected_gpu_cost(
                        topic,
                        slot["request"],
                        gpu_only["gpu_hours"],
                        budget_gpu_hours=slot["contract"]["budget"]["gpu_hours"],
                    )
                except ResourceCostMismatch as exc:
                    msg = f"{slot['request']}: {exc}"
                    # Keep positive known actual_gpuh intact (reconcile_harvest enforces max(preserved, harvested));
                    # only clear actual_gpuh when reported gpu_hours == 0 conflicted with real GPU execution.
                    self.bridge.mark_unknown_cost(slot["request"], msg, preserve_actual_gpuh=preserve_known_gpu)
                    raise ResourceCostMismatch(msg) from exc
                msg = (
                    f"{slot['request']}: execution receipt omitted cpu_seconds (null); "
                    "marked for engineering reconciliation (known actual_gpuh preserved)"
                )
                self.bridge.mark_unknown_cost(slot["request"], msg, preserve_actual_gpuh=True)
                raise ResourceCostMismatch(msg)
            cost = resources(dict(gpu_hours=raw_gpuh, cpu_seconds=raw_cpu))
            try:
                self.bridge.verify_collected_gpu_cost(
                    topic,
                    slot["request"],
                    cost["gpu_hours"],
                    budget_gpu_hours=slot["contract"]["budget"]["gpu_hours"],
                )
            except ResourceCostMismatch as exc:
                # Mark Bridge cost unknown (reconcile_needed) so monitor ops_recover can recover without permanent stop.json.
                msg = f"{slot['request']}: {exc}"
                self.bridge.mark_unknown_cost(slot["request"], msg)
                raise ResourceCostMismatch(msg) from exc
            attempt_dir = (self.repository / rec["request"]).parent / "attempts" / slot["attempt"]
            for ref in returned["artifacts"]:
                evidence(self.repository, ref, [scoped(self.repository, slot["workdir"]), attempt_dir])
            state["spent"] = add_costs(state["spent"], cost)
            slot.update(status="reported", outcome=returned["outcome"], artifacts=returned["artifacts"],
                        findings=returned["findings"], receipt=receipt, cost=cost)
            if exceeds(cost, slot["contract"]["budget"]) or exceeds(state["spent"], effective_budget(state, area=area, repository=self.repository)):
                plan_strategy.persist_holds(area, topic, {}, "reported resource overrun requires manual adjudication")
                slot["budget_overrun"] = True
            return {"item": item, "outcome": slot["outcome"], "spent": state["spent"], "receipt": receipt}

    def prepare_acceptance(self, area, state, due, *, close_unstarted=False, protocol_amendment=_UNSET):
        if state["pending_acceptance"] is not None:
            return state["requests"][state["pending_acceptance"]]
        batch = state["batch"]
        if batch is None:
            raise ValueError("no signed batch to accept")
        if any(slot["status"] in {"requested", "started"} for slot in batch["items"].values()):
            raise ValueError("execution receipt unresolved; reconcile the original attempt")
        for slot in batch["items"].values():
            if slot["status"] == "ready":
                if not close_unstarted:
                    raise ValueError("remaining ready items must be reported or explicitly closed unstarted")
                slot.update(
                    status="not_run",
                    outcome="not_run",
                    reason="explicit unstarted closeout; no Bridge request was issued",
                )
        proofs = [slot["receipt"]["path"] for slot in batch["items"].values() if slot["status"] == "reported"]
        packet = {"event": batch["event"], "prepare": batch["prepare"], "plan": batch["plan"],
                  "research_stage": batch["research_stage"],
                  "planning_receipt": batch["planning_receipt"], "items": batch["items"], "spent": state["spent"],
                  "bridge_evidence": [batch["plan"]["path"], *proofs[:6]]}
        if protocol_amendment is _UNSET:
            amendment = state.get("active_protocol_amendment")
            if amendment is None and self.local and (area / "codex_handoff.json").is_file():
                try:
                    amendment = read_object((area / "codex_handoff.json").read_bytes()).get("protocol_amendment")
                except (OSError, ValueError):
                    amendment = None
        else:
            amendment = protocol_amendment
        if amendment is not None:
            packet["protocol_amendment"] = amendment
        if "acceptance_thesis" in state["pack"]:
            packet["acceptance_thesis"] = state["pack"]["acceptance_thesis"]
        rec = self.arm(area, state, "accept", packet, due)
        state["pending_acceptance"] = rec["id"]
        return rec

    def acceptance_request(self, topic, due, *, close_unstarted=False):
        with self.transaction(topic) as (area, state):
            return self.prepare_acceptance(area, state, due, close_unstarted=close_unstarted)

    def _require_monitor_caller(self, state, action_label):
        """Enforce monitor-only authorization (AUTO_RESEARCH_MODE=explore + repo_manager_id.txt)."""
        pack = state["pack"]
        queue = self.bridge.state_path.parent
        active, _ = self.bridge.lane(pack["direction"])
        dir_env_sess = (os.environ.get("AUTO_RESEARCH_DIRECTION_SESSION") or "").strip()
        ag_env_cid = (os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
        mon_file = queue / "repo_manager_id.txt"
        mon_cid = mon_file.read_text(encoding="utf-8").strip() if mon_file.is_file() else ""
        if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
            raise ValueError(f"{action_label} requires AUTO_RESEARCH_MODE=explore")
        if not mon_cid:
            raise ValueError(f"{action_label} requires a deployed repo_manager_id.txt")
        present_sessions = [s for s in (dir_env_sess, ag_env_cid) if s]
        if not present_sessions:
            raise ValueError(f"{action_label} requires a bound monitor session ID")
        if dir_env_sess and ag_env_cid and dir_env_sess != ag_env_cid:
            raise ValueError(f"{action_label} conflicting session environment variables")
        forbidden_identities = {
            active, self.direction_session(state), pack["owner"], state["executor"], state["hub"],
        }
        for sess in present_sessions:
            if sess in forbidden_identities:
                raise ValueError(f"{action_label} cannot be invoked by the bound direction session or executor")
            if sess != mon_cid:
                raise ValueError(f"{action_label} session does not match repo_manager_id.txt")

    def _require_closed_engineering_review_for_request(self, area, state, topic, request_id, action_label):
        """Unconditionally enforce monitor caller authorization and a closed engineering review bound to this request."""
        self._require_monitor_caller(state, action_label)
        local_h = state.get("local_handoff")
        if not text(local_h):
            raise ValueError(f"{action_label} requires an active local_handoff")
        result_path = area / "codex_result.json"
        if not result_path.is_file() or result_path.resolve() != result_path:
            raise ValueError(f"{action_label} requires a closed codex_result.json engineering review first")
        res_obj = read_object(result_path.read_bytes())
        if (res_obj.get("topic") != topic
                or res_obj.get("outcome") != "review"
                or res_obj.get("review_kind") != "engineering"
                or res_obj.get("handoff_sha256") != local_h
                or not str(res_obj.get("reason") or "").startswith(f"{request_id}:")):
            raise ValueError(
                f"{action_label} requires codex_result.json with outcome='review', review_kind='engineering', "
                f"matching handoff_sha256, and reason bound to {request_id}"
            )

    @staticmethod
    def _safe_finite_float(val):
        import math
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return None
        try:
            fv = float(val)
        except OverflowError:
            return None
        return fv if math.isfinite(fv) else None

    def reconcile(self, topic, request_id, record=None, *, harvest_reconciled=False):
        with self.transaction(topic, shared=bool(harvest_reconciled)) as (area, state):
            if (area / "reopen_tx.json").exists() or (area / "handoff_tx.json").exists():
                raise ValueError("pending reopen/handoff transaction journal must be finalized before reconcile")
            rec = state["requests"].get(request_id)
            if (rec is None or "rejection" in rec or "replacement" in rec
                    or "interrupted_reconcile" in rec or "harvest_reconcile" in rec
                    or "science_harvest_collect" in rec):
                raise ValueError("unknown or already reconciled original Bridge request")
            if harvest_reconciled:
                if record is not None:
                    raise ValueError("--harvest-reconciled cannot be combined with --record")
                if rec["role"] != "execution":
                    raise ValueError("harvest-reconciled settlement applies only to execution requests")
                self._require_closed_engineering_review_for_request(
                    area, state, topic, request_id, "reconcile --harvest-reconciled"
                )
                batch = state["batch"]
                slots = [] if batch is None else [x for x in batch["items"].values() if x.get("request") == request_id]
                if len(slots) != 1 or slots[0]["status"] != "started":
                    raise ValueError("harvest-reconciled settlement requires a single started execution item")
                slot = slots[0]
                slot_attempt = slot.get("attempt")
                if not text(slot_attempt):
                    raise ValueError("started execution slot missing attempt_id; cannot settle harvest")
                bstate = self.bridge.state(required=True)
                rk = (bstate.get("by_request_key") or {}).get(request_id)
                mid = rk.get("primary_mail") if isinstance(rk, dict) else None
                job = (bstate.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
                if (not isinstance(rk, dict) or rk.get("status") != "done"
                        or not isinstance(job, dict) or job.get("status") != "done"
                        or job.get("pid") is not None or job.get("worker_pid") is not None):
                    raise ValueError("Bridge host state is not a completed reconcile-harvest execution")
                if job.get("attempt_id") != slot_attempt or rk.get("attempt_id") != slot_attempt:
                    raise ValueError("Bridge host harvest attempt_id does not match started execution slot")
                if (job.get("contract") != rec.get("contract")
                        or rk.get("evidence_digest") != rec.get("evidence_digest")):
                    raise ValueError("Bridge host harvest contract/digest does not match original execution request")
                local_h = state.get("local_handoff")
                if local_h and (rec.get("local_handoff") != local_h
                                or rk.get("local_handoff") != local_h
                                or job.get("local_handoff") != local_h):
                    raise ValueError("Bridge host harvest local_handoff does not match active handoff generation")
                if rk.get("reconciled_science_harvest") is not None:
                    raise ValueError("request already carries reconciled_science_harvest; cannot settle as infrastructure")
                rh = rk.get("reconciled_harvest")
                if not isinstance(rh, dict):
                    raise ValueError("Bridge host record lacks reconciled_harvest proof; run reconcile-harvest --apply first")
                hstat = rh.get("harvest_status")
                task_ids = [str(tid) for tid in (rh.get("task_ids") or []) if str(tid)]
                if (rh.get("request") != request_id
                        or rh.get("mode") != "infrastructure"
                        or hstat not in HARVEST_INFRA_STATUSES
                        or not task_ids):
                    raise ValueError("reconciled_harvest proof has invalid request, mode, harvest_status, or task_ids")
                actual_f = self._safe_finite_float(rk.get("actual_gpuh"))
                if actual_f is None or actual_f <= 0:
                    raise ValueError("reconciled_harvest requires positive finite actual_gpuh")
                rh_actual_f = self._safe_finite_float(rh.get("actual_gpuh"))
                if rh_actual_f is None or abs(actual_f - rh_actual_f) > 1e-6:
                    raise ValueError("reconciled_harvest proof actual_gpuh mismatches Bridge record")
                if "cpu_seconds" not in rh:
                    raise ValueError("reconciled_harvest proof missing explicit cpu_seconds")
                cpu_f = self._safe_finite_float(rh["cpu_seconds"])
                if cpu_f is None or cpu_f < 0:
                    raise ValueError("reconciled_harvest requires non-negative finite cpu_seconds")
                rh_tasks = rh.get("tasks")
                if (not isinstance(rh_tasks, list) or not rh_tasks
                        or not all(isinstance(tp, dict) for tp in rh_tasks)
                        or [str(tp.get("task_id") or "") for tp in rh_tasks] != task_ids):
                    raise ValueError("reconciled_harvest proof has invalid tasks/task_ids")
                sum_rh_gpuh = 0.0
                sum_rh_cpu = 0.0
                for tp_rh in rh_tasks:
                    tp_ag = self._safe_finite_float(tp_rh.get("actual_gpuh"))
                    tp_cp = self._safe_finite_float(tp_rh.get("cpu_seconds"))
                    if tp_ag is None or tp_ag <= 0 or tp_cp is None or tp_cp < 0:
                        raise ValueError("reconciled_harvest task proof has invalid actual_gpuh or cpu_seconds")
                    sum_rh_gpuh += tp_ag
                    sum_rh_cpu += tp_cp
                if actual_f + 1e-6 < round(sum_rh_gpuh, 6):
                    raise ValueError("reconciled_harvest aggregate actual_gpuh under-bills task sum")
                if cpu_f + 1e-3 < round(sum_rh_cpu, 6):
                    raise ValueError("reconciled_harvest aggregate cpu_seconds under-bills task sum")
                is_legacy_done_rh = bool(rh.get("legacy_done_null_cost"))
                self._verify_null_cost_replies(
                    rec,
                    request_id,
                    slot_attempt,
                    allowed_outcomes=({"infrastructure", "not_run"} if is_legacy_done_rh else {"infrastructure", "not_run", "completed"}),
                    override_allowed=(rh.get("null_cost_reply_override") is True),
                    err_no_override="attempt already produced a reply.json; collect or audit its original result",
                    err_invalid="attempt already produced an unverified or complete-cost reply.json; collect or audit its original result",
                    redirect_label="during harvest reconcile",
                    expected_parent_sha=job.get("reply_sha256"),
                    expected_attempt_sha=rh.get("verified_attempt_reply_sha256"),
                    expected_truncated_sha=rh.get("ignored_truncated_attempt_reply_sha256"),
                    job_rc=job.get("rc"),
                    settled_actual_gpuh=actual_f,
                    settled_cpu_seconds=cpu_f,
                    legacy_done_null_cost=is_legacy_done_rh,
                )
                self.bridge.ensure_gpu_available(
                    topic,
                    request_id,
                    required=True,
                    allow_verified_reconciled_harvest=True,
                )
                already_booked = set(state.get("reconciled_harvest_rks") or [])
                booked_tids = set(state.get("reconciled_harvest_tids") or [])
                if request_id in already_booked:
                    raise ValueError(f"reconciled harvest request already booked: {request_id}")
                overlap = sorted(set(task_ids) & booked_tids)
                if overlap:
                    raise ValueError(f"reconciled harvest task_ids already booked by another request: {overlap}")
                add_gpu = round(actual_f, 6)
                add_cpu = round(cpu_f, 6)
                cost = {"gpu_hours": add_gpu, "cpu_seconds": add_cpu}
                spent = state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
                spent["gpu_hours"] = round(float(spent.get("gpu_hours") or 0.0) + add_gpu, 6)
                spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + add_cpu, 6)
                already_booked.add(request_id)
                booked_tids.update(task_ids)
                state["reconciled_harvest_rks"] = sorted(already_booked)
                state["reconciled_harvest_tids"] = sorted(booked_tids)
                settled_outcome = hstat if hstat in RESULT_OUTCOMES else "infrastructure"
                slot.update(
                    status="not_run",
                    outcome=settled_outcome,
                    cost=cost,
                    reason=f"Host harvest-reconciled actual-cost settlement ({hstat}, tasks={','.join(task_ids)})",
                    harvest_reconciled=True,
                    reconciled_harvest=rh,
                )
                overrun = (
                    exceeds(cost, slot["contract"]["budget"])
                    or exceeds(state["spent"], effective_budget(state, area=area, repository=self.repository))
                )
                if overrun:
                    plan_strategy.persist_holds(
                        area, topic, {}, "harvest-reconciled resource overrun requires manual adjudication"
                    )
                    slot["budget_overrun"] = True
                rec["harvest_reconcile"] = {
                    "actual_gpuh": add_gpu,
                    "cpu_seconds": add_cpu,
                    "task_ids": task_ids,
                    "harvest_status": hstat,
                    "harvest_sha256": rh.get("harvest_sha256"),
                    "budget_overrun": overrun,
                    "at": timestamp(),
                }
                if rh.get("legacy_alias_upgrades"):
                    rec["harvest_reconcile"]["legacy_alias_upgrades"] = copy.deepcopy(rh["legacy_alias_upgrades"])
                return {"topic": topic, "request": request_id, "harvest_reconcile": rec["harvest_reconcile"]}
            if record is not None:
                if rec["role"] != "execution":
                    raise ValueError("interrupted zero-side-effect reconcile applies only to execution requests")
                batch = state["batch"]
                slots = [] if batch is None else [x for x in batch["items"].values() if x.get("request") == request_id]
                if len(slots) != 1 or slots[0]["status"] != "started":
                    raise ValueError("interrupted reconcile requires a single started execution item")
                slot = slots[0]
                queue = self.bridge.state_path.parent
                approved_path = f"general_recoveries/{topic}/{request_id}.json"
                if not description(record, {"path", "sha256"}) or record["path"] != approved_path:
                    raise ValueError("interrupted reconcile must reference the original deployed manager approval")
                approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
                active, manager = self.bridge.lane(state["pack"]["direction"])
                issuer = approval.get("issued_by")
                if (approval.get("status") != "APPROVED"
                        or issuer not in {manager, "controller", "idea-manager"}
                        or not text(issuer) or issuer in {active, state["pack"]["owner"], state["executor"], state["hub"]}
                        or approval.get("zero_side_effect_verified") is not True
                        or any(approval.get(key) != value for key, value in {
                            "topic": topic, "request": request_id, "role": "execution",
                            "generation": state["generation"],
                            "request_sha256": rec["request_sha256"], "direction_session": active,
                        }.items())
                        or not text(approval.get("source")) or not text(approval.get("unavailable"))):
                    raise ValueError("manager approval does not authorize zero-side-effect interrupted reconcile")
                bstate = self.bridge.state(required=True)
                rk = bstate.get("by_request_key", {}).get(request_id, {})
                job = bstate.get("jobs", {}).get(rk.get("primary_mail"), {})
                if (rk.get("status") not in {"reconcile_needed", "reconciled_not_run"}
                        or job.get("status") not in {"reconcile_needed", "reconciled_not_run"}
                        or job.get("pid") is not None):
                    raise ValueError("Bridge host state is not an idle reconcile_needed interrupted execution")
                workdir = scoped(self.repository, slot["workdir"])
                if workdir.exists() and any(workdir.iterdir()):
                    raise ValueError("isolated work directory is non-empty; cannot reconcile as zero-side-effect")
                attempt_dir = (self.repository / rec["request"]).parent / "attempts" / slot["attempt"]
                if (attempt_dir / "reply.json").is_file() or (self.repository / rec["request"]).with_name("reply.json").is_file():
                    raise ValueError("attempt already produced a reply.json; collect or audit its original result")
                self.bridge.ensure_gpu_available(topic, request_id, required=slot["contract"]["budget"]["gpu_hours"] > 0)
                slot.update(
                    status="not_run",
                    reason="Host-audited zero-side-effect interrupted execution reconciled",
                    zero_side_effect_reconciled=True,
                    reconcile_authority=record,
                )
                rec["interrupted_reconcile"] = {"authority": record, "approval": approval,
                                                "bridge_status": job.get("status"), "at": timestamp()}
                if hasattr(self.bridge.host, "reconcile_zero_cost_archived_requests"):
                    self.bridge.host.reconcile_zero_cost_archived_requests(
                        [request_id],
                        f"interrupted zero-side-effect reconcile for {topic}",
                        allow_unknown_without_reply=True,
                    )
                return {"topic": topic, "request": request_id, "interrupted_reconcile": rec["interrupted_reconcile"]}
            reply = self.bridge.rejected(rec)
            if rec["role"] == "execution":
                batch = state["batch"]
                slots = [] if batch is None else [x for x in batch["items"].values() if x.get("request") == request_id]
                request = self.repository / rec["request"]
                marker_path = request.parent / "start.json"
                failure_path = request.parent / "start-denied.json"
                denied = (marker_path.is_file() and failure_path.is_file()
                          and read_object(failure_path.read_bytes()).get("claim")
                          == read_object(marker_path.read_bytes()))
                if (len(slots) != 1 or slots[0]["status"] != "requested"
                        or (marker_path.exists() and not denied)):
                    raise ValueError("a claimed or uncertain execution must follow its original result and resource reconciliation")
                self.bridge.ensure_gpu_available(topic, request_id, required=slots[0]["contract"]["budget"]["gpu_hours"] > 0)
                slots[0].update(status="not_run", reason="Bridge definitively rejected before an authorized start",
                                receipt=pointer(self.repository, reply))
            else:
                slot = "pending_plan" if rec["role"] == "plan" else "pending_acceptance"
                if state[slot] != request_id:
                    raise ValueError("rejection is outside the current staged request")
                state[slot] = None
                if (state["batch"] is None and state["pending_plan"] is None
                        and state["pending_acceptance"] is None and state.get("pending_generation")):
                    state["generation"] = state.pop("pending_generation")
            rec["rejection"] = pointer(self.repository, reply)
            return {"topic": topic, "request": request_id, "rejection": rec["rejection"]}

    def _verify_null_cost_replies(
        self,
        rec,
        request_id,
        slot_attempt,
        *,
        allowed_outcomes,
        override_allowed,
        err_no_override,
        err_invalid,
        redirect_label,
        expected_parent_sha=None,
        expected_attempt_sha=None,
        expected_truncated_sha=None,
        job_rc=None,
        settled_actual_gpuh=None,
        settled_cpu_seconds=None,
        legacy_done_null_cost=False,
    ):
        """Validate parent + isolated attempt reply.json files consistently with host promotion semantics."""
        req_p = self.repository / rec["request"]
        parent_reply_p = req_p.with_name("reply.json")
        att_root = req_p.parent / "attempts"
        att_replies = sorted(att_root.glob("*/reply.json")) if att_root.is_dir() else []
        parent_raw = None
        has_parent_sha = isinstance(expected_parent_sha, str) and bool(expected_parent_sha.strip())
        if legacy_done_null_cost and (not has_parent_sha or not override_allowed):
            raise ValueError(err_invalid)
        if has_parent_sha:
            if not override_allowed:
                raise ValueError(err_no_override)
            if not parent_reply_p.is_file() or parent_reply_p.resolve() != parent_reply_p:
                raise ValueError(err_invalid)
            parent_raw = parent_reply_p.read_bytes()
            if digest(parent_raw) != expected_parent_sha.strip().lower():
                raise ValueError(err_invalid)
        has_att_sha = isinstance(expected_attempt_sha, str) and bool(expected_attempt_sha.strip())
        has_trunc_sha = isinstance(expected_truncated_sha, str) and bool(expected_truncated_sha.strip())
        existing_replies = [
            p for p in (parent_reply_p, *att_replies)
            if p.is_file() or (p == parent_reply_p and parent_raw is not None)
        ]
        if not existing_replies:
            if has_att_sha or has_trunc_sha:
                raise ValueError(err_invalid)
            return
        if not override_allowed:
            raise ValueError(err_no_override)
        expected_fields = {
            "attempt_id": slot_attempt,
            "evidence_digest": rec.get("evidence_digest"),
            "kind": rec.get("kind"),
        }
        if not all(isinstance(v, str) and bool(v.strip()) for v in expected_fields.values()):
            raise ValueError(err_invalid)
        first_norm = None
        matched_att_sha = False
        matched_trunc_sha = False
        for rp in existing_replies:
            is_parent = rp == parent_reply_p
            if not is_parent and rp.parent.name != slot_attempt:
                raise ValueError(err_invalid)
            if is_parent and parent_raw is not None:
                rp_raw = parent_raw
            else:
                if rp.resolve() != rp:
                    raise ValueError(f"redirected original reply.json {redirect_label}")
                rp_raw = rp.read_bytes()
            rp_sha = digest(rp_raw)
            if (not is_parent and not has_parent_sha and not parent_reply_p.is_file()
                    and has_trunc_sha and job_rc not in (None, 0)):
                try:
                    json.loads(rp_raw.decode("utf-8-sig"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if hasattr(self.bridge.host, "_parse_genuine_eof_truncated_json"):
                        trunc_info = self.bridge.host._parse_genuine_eof_truncated_json(
                            rp_raw,
                            forbid_positive_gpuh=False,
                            expected_identity={
                                "id": request_id,
                                "attempt_id": slot_attempt,
                                "evidence_digest": rec.get("evidence_digest"),
                                "kind": rec.get("kind"),
                                "packet_sha256": (rec.get("packet") or {}).get("sha256"),
                                "allowed_outcomes": allowed_outcomes,
                            },
                        )
                    else:
                        trunc_info = None
                    if trunc_info is not None and rp_sha == expected_truncated_sha.strip().lower():
                        t_gpu = trunc_info.get("completed_gpuh")
                        t_cpu = trunc_info.get("completed_cpu_seconds")
                        if t_gpu is not None and settled_actual_gpuh is not None and t_gpu > settled_actual_gpuh + 1e-6:
                            raise ValueError(err_invalid) from None
                        if t_cpu is not None and settled_cpu_seconds is not None and t_cpu > settled_cpu_seconds + 1e-3:
                            raise ValueError(err_invalid) from None
                        matched_trunc_sha = True
                        continue
                    raise ValueError(err_invalid) from None
            if not is_parent and not has_parent_sha and has_att_sha:
                if rp_sha != expected_attempt_sha.strip().lower():
                    raise ValueError(err_invalid)
                matched_att_sha = True
            robj = read_object(rp_raw)
            rgen = robj.get("general") if isinstance(robj, dict) else None
            fields_ok = isinstance(robj, dict) and all(
                (robj.get(fk) == fexp) if is_parent else (robj.get(fk) in (None, "", fexp))
                for fk, fexp in expected_fields.items()
            )
            expected_pkt = (rec.get("packet") or {}).get("sha256")
            pkt_ok = (
                not expected_pkt
                or not isinstance(rgen, dict)
                or rgen.get("packet_sha256") in (None, "")
                or rgen.get("packet_sha256") == expected_pkt
            )
            id_ok = (
                fields_ok
                and robj.get("id") == request_id
                and isinstance(rgen, dict)
                and rgen.get("role") == "execution"
                and rgen.get("outcome") in allowed_outcomes
                and pkt_ok
            )
            if not id_ok:
                raise ValueError(err_invalid)
            if legacy_done_null_cost and (robj.get("verdict") != "BLOCKED" or robj.get("gpuh") is not None):
                raise ValueError(err_invalid)
            rgpu = robj.get("gpuh")
            if rgpu is not None:
                rgpu_f = self._safe_finite_float(rgpu)
                if rgpu_f is None or rgpu_f < 0.0:
                    raise ValueError(err_invalid)
                if settled_actual_gpuh is not None and rgpu_f > settled_actual_gpuh + 1e-6:
                    raise ValueError(err_invalid)
            rcpu = rgen.get("cpu_seconds")
            if rcpu is not None:
                rcpu_f = self._safe_finite_float(rcpu)
                if rcpu_f is None or rcpu_f < 0.0:
                    raise ValueError(err_invalid)
                if settled_cpu_seconds is not None and rcpu_f > settled_cpu_seconds + 1e-3:
                    raise ValueError(err_invalid)
            norm = {**robj, **expected_fields, **({"gpuh": None} if "gpuh" not in robj else {})}
            if first_norm is None:
                first_norm = norm
            elif norm != first_norm:
                raise ValueError(err_invalid)
        if not has_parent_sha and has_att_sha and not matched_att_sha:
            raise ValueError(err_invalid)
        if not has_parent_sha and has_trunc_sha and not matched_trunc_sha:
            raise ValueError(err_invalid)

    def collect_harvest(self, topic, request_id):
        """Collect a host-verified completed done/rc=0 scientific harvest in-place so the batch can enter read-only accept."""
        with self.transaction(topic, shared=True) as (area, state):
            if (area / "reopen_tx.json").exists() or (area / "handoff_tx.json").exists():
                raise ValueError("pending reopen/handoff transaction journal must be finalized before collect-harvest")
            rec = state["requests"].get(request_id)
            if (rec is None or "rejection" in rec or "replacement" in rec
                    or "interrupted_reconcile" in rec or "harvest_reconcile" in rec
                    or "science_harvest_collect" in rec):
                raise ValueError("unknown or already settled original Bridge request")
            if rec["role"] != "execution":
                raise ValueError("collect-harvest applies only to execution requests")
            self._require_closed_engineering_review_for_request(
                area, state, topic, request_id, "collect-harvest"
            )
            batch = state["batch"]
            slots = [] if batch is None else [
                (name, x) for name, x in batch["items"].items() if x.get("request") == request_id
            ]
            if len(slots) != 1 or slots[0][1]["status"] != "started":
                raise ValueError("collect-harvest requires a single started execution item")
            item_name, slot = slots[0]
            slot_attempt = slot.get("attempt")
            if not text(slot_attempt):
                raise ValueError("started execution slot missing attempt_id; cannot collect science harvest")
            bstate = self.bridge.state(required=True)
            rk = (bstate.get("by_request_key") or {}).get(request_id)
            mid = rk.get("primary_mail") if isinstance(rk, dict) else None
            job = (bstate.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
            if (not isinstance(rk, dict) or rk.get("status") != "done"
                    or not isinstance(job, dict) or job.get("status") != "done"
                    or job.get("pid") is not None or job.get("worker_pid") is not None):
                raise ValueError("Bridge host state is not a completed reconcile-harvest --science execution")
            if job.get("attempt_id") != slot_attempt or rk.get("attempt_id") != slot_attempt:
                raise ValueError("Bridge host science harvest attempt_id does not match started execution slot")
            if (job.get("contract") != rec.get("contract")
                    or rk.get("evidence_digest") != rec.get("evidence_digest")):
                raise ValueError("Bridge host science harvest contract/digest does not match original execution request")
            local_h = state.get("local_handoff")
            if local_h and (rec.get("local_handoff") != local_h
                            or rk.get("local_handoff") != local_h
                            or job.get("local_handoff") != local_h):
                raise ValueError("Bridge host science harvest local_handoff does not match active handoff generation")
            if rk.get("reconciled_harvest") is not None:
                raise ValueError("request already carries infrastructure reconciled_harvest; cannot collect as science")
            rsh = rk.get("reconciled_science_harvest")
            if not isinstance(rsh, dict) or rsh.get("mode") != "science" or rsh.get("request") != request_id:
                raise ValueError("Bridge host record lacks reconciled_science_harvest proof; run reconcile-harvest --science --apply first")
            tasks_proof = rsh.get("tasks")
            task_ids = rsh.get("task_ids")
            if (not isinstance(tasks_proof, list) or not tasks_proof
                    or not all(isinstance(p, dict) for p in tasks_proof)
                    or not isinstance(task_ids, list) or not task_ids
                    or [p.get("task_id") for p in tasks_proof] != task_ids):
                raise ValueError("reconciled_science_harvest proof has invalid tasks/task_ids")
            hstat = str(rsh.get("harvest_status") or "").strip().lower()
            if not is_valid_science_harvest_status(hstat, has_science_payload=True):
                raise ValueError(f"reconciled_science_harvest has unsupported harvest_status={hstat!r}")
            actual_f = self._safe_finite_float(rk.get("actual_gpuh"))
            if actual_f is None or actual_f <= 0:
                raise ValueError("reconciled_science_harvest requires positive finite actual_gpuh")
            rsh_actual_f = self._safe_finite_float(rsh.get("actual_gpuh"))
            if rsh_actual_f is None or abs(actual_f - rsh_actual_f) > 1e-6:
                raise ValueError("reconciled_science_harvest proof actual_gpuh mismatches Bridge record")
            if "cpu_seconds" not in rsh:
                raise ValueError("reconciled_science_harvest proof missing explicit cpu_seconds")
            cpu_f = self._safe_finite_float(rsh["cpu_seconds"])
            if cpu_f is None or cpu_f < 0:
                raise ValueError("reconciled_science_harvest requires non-negative finite cpu_seconds")
            attempt_dir = (self.repository / rec["request"]).parent / "attempts" / slot_attempt
            self._verify_null_cost_replies(
                rec,
                request_id,
                slot_attempt,
                allowed_outcomes={"completed"},
                override_allowed=(rsh.get("null_cost_reply_override") is True),
                err_no_override="attempt already produced a reply.json; use normal collect instead of collect-harvest",
                err_invalid="attempt already produced an unverified or complete-cost reply.json; use normal collect instead of collect-harvest",
                redirect_label="during collect-harvest",
                expected_parent_sha=job.get("reply_sha256"),
                expected_attempt_sha=rsh.get("verified_attempt_reply_sha256"),
                expected_truncated_sha=rsh.get("ignored_truncated_attempt_reply_sha256"),
                job_rc=job.get("rc"),
                settled_actual_gpuh=actual_f,
                settled_cpu_seconds=cpu_f,
            )
            self.bridge.ensure_gpu_available(
                topic,
                request_id,
                required=True,
                allow_verified_science_harvest=True,
            )
            already_booked = set(state.get("reconciled_harvest_rks") or [])
            booked_tids = set(state.get("reconciled_harvest_tids") or [])
            if request_id in already_booked:
                raise ValueError(f"harvest request already booked: {request_id}")
            overlap = sorted(set(task_ids) & booked_tids)
            if overlap:
                raise ValueError(f"harvest task_ids already booked by another request: {overlap}")

            workdir_abs = scoped(self.repository, slot["workdir"])
            repo_res = self.repository.resolve()
            lexical_workdir = repo_res / Path(slot["workdir"])
            if workdir_abs != lexical_workdir:
                raise ValueError("isolated attempt work directory is redirected")
            q_store = self.bridge.state_path.parent / "gpu_tasks.json"
            q_rows_by_id = {
                str(r.get("id") or ""): r
                for r in (read_object(q_store.read_bytes()).get("tasks") or [])
                if isinstance(r, dict) and r.get("id")
            }
            sha_map = rsh.get("harvest_sha256_by_task") or {}
            artifacts: list[dict] = []
            findings: list[str] = []
            tp_statuses: set[str] = set()
            sum_min_gpuh = 0.0
            sum_min_cpu = 0.0
            sum_tp_gpuh = 0.0
            sum_tp_cpu = 0.0
            for tp in tasks_proof:
                tid_tp = str(tp.get("task_id") or "")
                hp = tp.get("harvest_path")
                hsha = str(tp.get("harvest_sha256") or "").lower()
                tp_stat = str(tp.get("harvest_status") or "").strip().lower()
                if not tid_tp or not text(hp) or not hsha or not is_valid_science_harvest_status(tp_stat, has_science_payload=True):
                    raise ValueError("reconciled_science_harvest task proof missing valid task_id, path, sha256, or status")
                tp_ag = self._safe_finite_float(tp.get("actual_gpuh"))
                tp_cp = self._safe_finite_float(tp.get("cpu_seconds"))
                tp_csrc = str(tp.get("cpu_seconds_source") or "").strip().lower()
                if tp_ag is None or tp_ag <= 0 or tp_cp is None or tp_cp < 0:
                    raise ValueError(f"reconciled_science_harvest task proof {tid_tp} has invalid actual_gpuh or cpu_seconds")
                if tp_csrc not in {"reported", "wall_clock_fallback"}:
                    raise ValueError(
                        f"reconciled_science_harvest task proof {tid_tp} has invalid cpu_seconds_source={tp.get('cpu_seconds_source')!r}"
                    )
                sum_tp_gpuh += tp_ag
                sum_tp_cpu += tp_cp
                tp_statuses.add(tp_stat)
                map_sha = str(sha_map.get(tid_tp) or "").lower()
                if map_sha != hsha or (len(tasks_proof) == 1 and str(rsh.get("harvest_sha256") or "").lower() != hsha):
                    raise ValueError(f"reconciled_science_harvest split-proof sha256 mismatch for {tid_tp}")
                art_lex = repo_res / Path(hp)
                if art_lex.resolve() != art_lex:
                    raise ValueError(f"reconciled_science_harvest artifact path is redirected: {hp}")
                art_ptr = {"path": hp, "sha256": hsha}
                raw_art = evidence(self.repository, art_ptr, [workdir_abs])
                art_obj = read_object(raw_art)
                art_stat = str(art_obj.get("status") or "").strip().lower()
                if is_valid_science_harvest_status(art_stat):
                    art_stat_ok = True
                else:
                    art_has_sci = (
                        hasattr(self.bridge.host, "_has_substantive_science_payload")
                        and self.bridge.host._has_substantive_science_payload(art_obj)
                    )
                    art_stat_ok = (
                        tp.get("harvest_status_source") == "science_payload_status"
                        and is_valid_science_harvest_status(art_stat, has_science_payload=art_has_sci)
                    )
                if not art_stat_ok or art_stat != tp_stat:
                    raise ValueError(
                        f"science harvest artifact status={art_stat!r} invalid or conflicts with proof status={tp_stat!r}"
                    )
                if "completed" in art_obj and art_obj["completed"] is not None and art_obj["completed"] is not True:
                    raise ValueError(
                        f"science harvest artifact {hp} contradicts completion with completed={art_obj['completed']!r}"
                    )
                fail_stack = [(art_obj, 0)]
                while fail_stack:
                    cur_f, depth_f = fail_stack.pop()
                    if depth_f > 20:
                        raise ValueError(f"science harvest artifact {hp} exceeds maximum nesting depth")
                    if isinstance(cur_f, dict):
                        for fk_raw, fv_fail in cur_f.items():
                            fk_l = str(fk_raw).strip().lower()
                            if fk_l in ("error", "exception", "traceback", "fatal_error", "child_error") and not (
                                fv_fail is None or fv_fail is False or fv_fail == "" or fv_fail == [] or fv_fail == {}
                            ):
                                raise ValueError(
                                    f"science harvest artifact {hp} contains contradictory failure field {fk_l!r}"
                                )
                            if fk_l == "trace" and ((isinstance(fv_fail, str) and bool(fv_fail.strip())) or (isinstance(fv_fail, dict) and bool(fv_fail))):
                                raise ValueError(
                                    f"science harvest artifact {hp} contains contradictory crash trace field"
                                )
                            if fk_l in ("child_rc", "returncode", "exit_code") and not (
                                type(fv_fail) is int and fv_fail == 0
                            ):
                                raise ValueError(
                                    f"science harvest artifact {hp} contains non-zero exit field {fk_l}={fv_fail!r}"
                                )
                            if isinstance(fv_fail, (dict, list)):
                                fail_stack.append((fv_fail, depth_f + 1))
                    elif isinstance(cur_f, list):
                        for it_f in cur_f:
                            if isinstance(it_f, (dict, list)):
                                fail_stack.append((it_f, depth_f + 1))
                q_row = q_rows_by_id.get(tid_tp) or {}
                cg_row = q_row.get("codex_general") if isinstance(q_row.get("codex_general"), dict) else {}
                strict_cg_bound = (
                    q_row.get("argv_task") == request_id
                    and cg_row.get("topic") == topic
                    and cg_row.get("request") == request_id
                    and cg_row.get("attempt") == slot_attempt
                )
                if "request" in art_obj:
                    if art_obj["request"] != request_id:
                        raise ValueError(f"science harvest artifact {hp} request mismatches {request_id}")
                elif not strict_cg_bound:
                    raise ValueError(f"science harvest artifact {hp} omits request without strict codex_general binding")
                if "attempt" in art_obj:
                    if art_obj["attempt"] != slot_attempt:
                        raise ValueError(f"science harvest artifact {hp} attempt mismatches {slot_attempt}")
                elif not strict_cg_bound:
                    raise ValueError(f"science harvest artifact {hp} omits attempt without strict codex_general binding")
                art_wall_s = _extract_harvest_wall_seconds(art_obj, strict=True, exc_cls=ValueError, label=f"science harvest artifact {hp}")
                art_cpu_s = _validate_harvest_cpu_seconds(art_obj, strict=True, exc_cls=ValueError, label=f"science harvest artifact {hp}")
                pos_w_c, _pr_c, nr_prior_c = _extract_attempt_wall_bounds(
                    q_row, exc_cls=ValueError, label=f"queue task {tid_tp}", strict_record_dicts=True
                )
                rem_s_c = 0.0
                if (str(q_row.get("node") or "") in ("colab-g1", "boden-4090d")
                        and hasattr(self.bridge.host, "_read_g1_remote_duration")):
                    try:
                        _, r_dur_c = self.bridge.host._read_g1_remote_duration(self.repository, tid_tp, request_id, hsha)
                        r_dur_fc = self._safe_finite_float(r_dur_c)
                        if r_dur_fc is not None and r_dur_fc > 0.0:
                            rem_s_c = r_dur_fc
                    except (OSError, ValueError):
                        rem_s_c = 0.0
                ver_s_c = max(art_wall_s, rem_s_c)
                min_billed_c = (ver_s_c + sum(nr_prior_c)) if ver_s_c > 0.0 else sum(pos_w_c)
                if min_billed_c <= 0.0:
                    raise ValueError(f"science harvest artifact {hp} lacks positive verified duration")
                if tp_csrc == "reported" and art_cpu_s is None:
                    raise ValueError(f"reconciled_science_harvest task proof {tid_tp} claims reported CPU without artifact CPU")
                tp_min_cpu = art_cpu_s if (tp_csrc == "reported" and art_cpu_s is not None) else max(art_cpu_s or 0.0, min_billed_c)
                sum_min_gpuh += max(1e-6, round(min_billed_c / 3600.0, 6))
                sum_min_cpu += tp_min_cpu
                artifacts.append(art_ptr)
                findings.append(
                    f"{hp} (host-verified done/rc=0 science harvest, status={tp_stat}, task={tid_tp})"
                )
            expected_agg_stat = next(iter(tp_statuses)) if len(tp_statuses) == 1 else "completed"
            if hstat != expected_agg_stat:
                raise ValueError(
                    f"reconciled_science_harvest aggregate status={hstat!r} conflicts with task status={expected_agg_stat!r}"
                )
            if actual_f + 1e-6 < round(sum_tp_gpuh, 6):
                raise ValueError(
                    f"reconciled_science_harvest actual_gpuh ({actual_f}) under-bills task sum ({sum_tp_gpuh})"
                )
            if cpu_f + 1e-3 < round(sum_tp_cpu, 6):
                raise ValueError(
                    f"reconciled_science_harvest cpu_seconds ({cpu_f}) under-bills task sum ({sum_tp_cpu})"
                )
            if actual_f + 1e-6 < round(sum_min_gpuh, 6):
                raise ValueError(
                    f"reconciled_science_harvest actual_gpuh ({actual_f}) under-bills verified artifact cost ({sum_min_gpuh})"
                )
            if cpu_f + 1e-3 < sum_min_cpu:
                raise ValueError(
                    f"reconciled_science_harvest cpu_seconds ({cpu_f}) under-bills verified artifact CPU ({sum_min_cpu})"
                )

            add_gpu = round(actual_f, 6)
            add_cpu = round(cpu_f, 6)
            cost = {"gpu_hours": add_gpu, "cpu_seconds": add_cpu}
            receipt_path = attempt_dir / "harvest-receipt.json"
            receipt_payload = {
                "schema_version": 1,
                "source": "host_science_harvest",
                "topic": topic,
                "item": item_name,
                "request": request_id,
                "attempt": slot_attempt,
                "task_ids": task_ids,
                "harvest_status": hstat,
                "artifacts": artifacts,
                "cost": cost,
                "proof_harvest_sha256": rsh.get("harvest_sha256"),
            }
            receipt_raw = encoded(receipt_payload)
            if receipt_path.exists():
                if receipt_path.resolve() != receipt_path or receipt_path.read_bytes() != receipt_raw:
                    raise ValueError(f"conflicting pre-existing harvest receipt at {receipt_path}")
            else:
                immutable(receipt_path, receipt_raw)
            receipt_ptr = pointer(self.repository, receipt_path)

            spent = state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
            spent["gpu_hours"] = round(float(spent.get("gpu_hours") or 0.0) + add_gpu, 6)
            spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + add_cpu, 6)
            already_booked.add(request_id)
            booked_tids.update(task_ids)
            state["reconciled_harvest_rks"] = sorted(already_booked)
            state["reconciled_harvest_tids"] = sorted(booked_tids)
            slot.update(
                status="reported",
                outcome="completed",
                artifacts=artifacts,
                findings=findings,
                receipt=receipt_ptr,
                cost=cost,
                science_harvest_collected=True,
                reconciled_science_harvest=rsh,
            )
            overrun = (
                exceeds(cost, slot["contract"]["budget"])
                or exceeds(state["spent"], effective_budget(state, area=area, repository=self.repository))
            )
            if overrun:
                plan_strategy.persist_holds(
                    area, topic, {}, "science-harvest resource overrun requires manual adjudication"
                )
                slot["budget_overrun"] = True
            rec["science_harvest_collect"] = {
                "actual_gpuh": add_gpu,
                "cpu_seconds": add_cpu,
                "task_ids": task_ids,
                "harvest_status": hstat,
                "harvest_sha256": rsh.get("harvest_sha256"),
                "receipt_sha256": receipt_ptr["sha256"],
                "artifacts": artifacts,
                "findings": findings,
                "budget_overrun": overrun,
                "at": timestamp(),
            }
            if rsh.get("legacy_alias_upgrades"):
                rec["science_harvest_collect"]["legacy_alias_upgrades"] = copy.deepcopy(rsh["legacy_alias_upgrades"])
            return {
                "topic": topic,
                "item": item_name,
                "request": request_id,
                "outcome": "completed",
                "spent": state["spent"],
                "receipt": receipt_ptr,
                "science_harvest_collect": rec["science_harvest_collect"],
            }

    def sync_harvest_upgrade(self, topic, request_id):
        """Book ONLY the monotonic delta of a host-audited legacy-alias harvest upgrade into controller state.

        Supports active batch slots, historical accepted batches (`history[]`), and reopened-batch direct bookings
        (`reopened_batches[].reconciled_actual_costs`), enforcing item + topic budget holds and full audit-chain integrity.
        """
        with self.transaction(topic, shared=True) as (area, state):
            if (area / "reopen_tx.json").exists() or (area / "handoff_tx.json").exists():
                raise ValueError("pending reopen/handoff transaction journal must be finalized before sync-harvest-upgrade")
            self._require_monitor_caller(state, "sync-harvest-upgrade")
            rec = state["requests"].get(request_id)
            if not isinstance(rec, dict) or rec.get("role") != "execution":
                raise ValueError("sync-harvest-upgrade requires an existing execution request")
            bstate = self.bridge.state(required=True)
            rk = (bstate.get("by_request_key") or {}).get(request_id)
            mid = rk.get("primary_mail") if isinstance(rk, dict) else None
            job = (bstate.get("jobs") or {}).get(mid) if isinstance(mid, str) else None
            if (not isinstance(rk, dict) or rk.get("status") != "done"
                    or not isinstance(job, dict) or job.get("status") != "done"
                    or job.get("pid") is not None or job.get("worker_pid") is not None):
                raise ValueError("Bridge host state is not a completed harvest record")

            # Locate all controller booking records (request-level meta and/or reopened_batches direct booking)
            reopened_cost_entries: list[dict] = []
            for rb in (state.get("reopened_batches") or []):
                if not isinstance(rb, dict):
                    continue
                rc_map = rb.get("reconciled_actual_costs")
                if isinstance(rc_map, dict) and isinstance(rc_map.get(request_id), dict):
                    reopened_cost_entries.append(rc_map[request_id])

            has_req_sci = isinstance(rec.get("science_harvest_collect"), dict)
            has_req_inf = isinstance(rec.get("harvest_reconcile"), dict)
            if has_req_sci and has_req_inf:
                raise ValueError("sync-harvest-upgrade found conflicting harvest_reconcile and science_harvest_collect")
            if has_req_sci or has_req_inf:
                is_science = has_req_sci
                meta_key = "science_harvest_collect" if is_science else "harvest_reconcile"
                meta = rec[meta_key]
            elif reopened_cost_entries:
                if isinstance(rk.get("reconciled_science_harvest"), dict) and rk.get("reconciled_harvest") is None:
                    is_science = True
                elif isinstance(rk.get("reconciled_harvest"), dict) and rk.get("reconciled_science_harvest") is None:
                    is_science = False
                else:
                    raise ValueError("Bridge host record has missing or conflicting harvest proof for reopened_batches sync")
                meta_key = "reopened_batches.reconciled_actual_costs"
                meta = reopened_cost_entries[-1]
            else:
                raise ValueError(
                    "sync-harvest-upgrade requires a previously settled harvest_reconcile, "
                    "science_harvest_collect, or reopened_batches reconciled_actual_costs entry"
                )
            proof_key = "reconciled_science_harvest" if is_science else "reconciled_harvest"
            other_proof_key = "reconciled_harvest" if is_science else "reconciled_science_harvest"
            if rk.get(other_proof_key) is not None or job.get(other_proof_key) is not None:
                raise ValueError(f"Bridge host record carries conflicting {proof_key} and {other_proof_key}")
            old_gpu = self._safe_finite_float(meta.get("actual_gpuh"))
            old_cpu = self._safe_finite_float(meta.get("cpu_seconds"))
            if old_gpu is None or old_gpu <= 0 or old_cpu is None or old_cpu < 0:
                raise ValueError(f"{meta_key} has invalid previously booked cost metadata")
            for extra_rb in reopened_cost_entries:
                eg = self._safe_finite_float(extra_rb.get("actual_gpuh"))
                ec = self._safe_finite_float(extra_rb.get("cpu_seconds"))
                if eg is None or ec is None or abs(eg - old_gpu) > 1e-6 or abs(ec - old_cpu) > 1e-3:
                    raise ValueError("inconsistent previously booked cost across controller records")

            proof = rk.get(proof_key)
            if not isinstance(proof, dict) or proof.get("request") != request_id:
                raise ValueError(f"Bridge host record lacks valid {proof_key}")
            if job.get(proof_key) != proof:
                raise ValueError(f"Bridge job {proof_key} diverges from by_request_key")
            upgrades = proof.get("legacy_alias_upgrades")
            if not isinstance(upgrades, list) or not upgrades or not all(isinstance(u, dict) for u in upgrades):
                raise ValueError(f"Bridge {proof_key} has no legacy_alias_upgrades audit entries")
            new_gpu = self._safe_finite_float(rk.get("actual_gpuh"))
            job_gpu = self._safe_finite_float(job.get("actual_gpuh"))
            proof_gpu = self._safe_finite_float(proof.get("actual_gpuh"))
            new_cpu = self._safe_finite_float(proof.get("cpu_seconds"))
            if (new_gpu is None or job_gpu is None or proof_gpu is None
                    or abs(new_gpu - proof_gpu) > 1e-6 or abs(job_gpu - new_gpu) > 1e-6
                    or new_cpu is None or new_cpu < 0):
                raise ValueError(f"Bridge {proof_key} has invalid upgraded cost metadata")
            new_gpu_r = round(new_gpu, 6)
            new_cpu_r = round(new_cpu, 6)
            proof_tasks = proof.get("tasks")
            proof_tids = proof.get("task_ids")
            if (not isinstance(proof_tasks, list) or not proof_tasks
                    or not all(isinstance(tp_u, dict) for tp_u in proof_tasks)
                    or not isinstance(proof_tids, list) or not proof_tids
                    or [str(tp_u.get("task_id") or "") for tp_u in proof_tasks] != [str(t) for t in proof_tids]):
                raise ValueError(f"Bridge {proof_key} has invalid tasks/task_ids")
            valid_proof_tids = {str(t) for t in proof_tids}
            sum_tp_gpu_u = 0.0
            sum_tp_cpu_u = 0.0
            for tp_u in proof_tasks:
                t_ag = self._safe_finite_float(tp_u.get("actual_gpuh"))
                t_cp = self._safe_finite_float(tp_u.get("cpu_seconds"))
                t_cs = str(tp_u.get("cpu_seconds_source") or "").strip().lower()
                if t_ag is None or t_ag <= 0 or t_cp is None or t_cp < 0 or t_cs not in {"reported", "wall_clock_fallback"}:
                    raise ValueError(f"Bridge {proof_key} task has invalid cost or cpu_seconds_source")
                sum_tp_gpu_u += t_ag
                sum_tp_cpu_u += t_cp
            if new_gpu_r + 1e-6 < round(sum_tp_gpu_u, 6) or new_cpu_r + 1e-3 < round(sum_tp_cpu_u, 6):
                raise ValueError(f"Bridge {proof_key} aggregate cost under-bills task sum")

            # Enforce immutable prefix preservation if controller already synced earlier upgrade entries
            prev_synced_upgrades = meta.get("legacy_alias_upgrades")
            if isinstance(prev_synced_upgrades, list) and prev_synced_upgrades:
                if (len(upgrades) < len(prev_synced_upgrades)
                        or upgrades[:len(prev_synced_upgrades)] != prev_synced_upgrades):
                    raise ValueError("Bridge legacy_alias_upgrades mutated previously synchronized audit prefix")

            prev_anchor_found = False
            prev_g = None
            prev_c = None
            for idx_u, u in enumerate(upgrades):
                ug0 = self._safe_finite_float(u.get("previous_actual_gpuh"))
                uc0 = self._safe_finite_float(u.get("previous_cpu_seconds"))
                ug1 = self._safe_finite_float(u.get("new_actual_gpuh"))
                uc1 = self._safe_finite_float(u.get("new_cpu_seconds"))
                dg_u = self._safe_finite_float(u.get("delta_gpuh"))
                dc_u = self._safe_finite_float(u.get("delta_cpu_seconds"))
                if (ug0 is None or uc0 is None or ug1 is None or uc1 is None
                        or dg_u is None or dc_u is None
                        or ug0 < 0 or uc0 < 0 or dg_u < 0 or dc_u < 0
                        or ug1 + 1e-6 < ug0 or uc1 + 1e-3 < uc0
                        or abs(dg_u - round(ug1 - ug0, 6)) > 1e-6
                        or abs(dc_u - round(uc1 - uc0, 6)) > 1e-3):
                    raise ValueError(f"legacy_alias_upgrades[{idx_u}] has invalid or non-monotonic bounds/deltas")
                td_list = u.get("tasks_delta")
                has_task_progress = False
                if td_list is not None:
                    if not isinstance(td_list, list) or not all(isinstance(td, dict) for td in td_list):
                        raise ValueError(f"legacy_alias_upgrades[{idx_u}] has malformed tasks_delta")
                    seen_td_tids: set[str] = set()
                    for td in td_list:
                        td_tid = str(td.get("task_id") or "")
                        tg0 = self._safe_finite_float(td.get("previous_actual_gpuh"))
                        tg1 = self._safe_finite_float(td.get("new_actual_gpuh"))
                        tdg = self._safe_finite_float(td.get("delta_gpuh"))
                        tc0 = self._safe_finite_float(td.get("previous_cpu_seconds"))
                        tc1 = self._safe_finite_float(td.get("new_cpu_seconds"))
                        tdc = self._safe_finite_float(td.get("delta_cpu_seconds"))
                        if (td_tid not in valid_proof_tids
                                or td_tid in seen_td_tids
                                or tg0 is None or tg1 is None or tdg is None
                                or tc0 is None or tc1 is None or tdc is None
                                or tg0 < 0 or tc0 < 0 or tdg < 0 or tdc < 0
                                or (tdg <= 1e-9 and tdc <= 1e-9)
                                or tg1 + 1e-6 < tg0 or tc1 + 1e-3 < tc0
                                or abs(tdg - round(tg1 - tg0, 6)) > 1e-6
                                or abs(tdc - round(tc1 - tc0, 6)) > 1e-3):
                            raise ValueError(f"legacy_alias_upgrades[{idx_u}] has invalid tasks_delta arithmetic")
                        seen_td_tids.add(td_tid)
                    has_task_progress = bool(td_list)
                is_pre142_schema_only = (idx_u == 0 and u.get("legacy_pre142_schema_migration") is True)
                if dg_u <= 1e-9 and dc_u <= 1e-9 and not has_task_progress and not is_pre142_schema_only:
                    raise ValueError(f"legacy_alias_upgrades[{idx_u}] has invalid or non-monotonic bounds/deltas")
                if prev_g is not None and (abs(ug0 - prev_g) > 1e-6 or abs(uc0 - prev_c) > 1e-3):
                    raise ValueError(f"legacy_alias_upgrades[{idx_u}] breaks contiguous audit chain")
                if abs(ug0 - old_gpu) <= 1e-6 and abs(uc0 - old_cpu) <= 1e-3:
                    prev_anchor_found = True
                prev_g, prev_c = ug1, uc1
            if abs(prev_g - new_gpu_r) > 1e-6 or abs(prev_c - new_cpu_r) > 1e-3:
                raise ValueError("legacy_alias_upgrades tail does not match current Bridge proof cost")
            self.bridge.ensure_gpu_available(
                topic,
                request_id,
                required=True,
                allow_verified_reconciled_harvest=(not is_science),
                allow_verified_science_harvest=is_science,
            )

            # Collect ALL matching slots across active batch, accepted history[], and reopened_batches[]
            matched_slots: list[tuple[str, str, dict]] = []
            batch = state.get("batch")
            if isinstance(batch, dict):
                for iname, s in (batch.get("items") or {}).items():
                    if isinstance(s, dict) and s.get("request") == request_id:
                        matched_slots.append(("batch", iname, s))
            for h_entry in (state.get("history") or []):
                if isinstance(h_entry, dict):
                    for iname, s in (h_entry.get("items") or {}).items():
                        if isinstance(s, dict) and s.get("request") == request_id:
                            matched_slots.append(("history", iname, s))
            for rb in (state.get("reopened_batches") or []):
                rb_batch = rb.get("batch") if isinstance(rb, dict) else None
                if isinstance(rb_batch, dict):
                    for iname, s in (rb_batch.get("items") or {}).items():
                        if isinstance(s, dict) and s.get("request") == request_id:
                            matched_slots.append(("reopened_batches", iname, s))

            slots_match_proof = all(s.get(proof_key) == proof for _, _, s in matched_slots)
            rb_match_upgrades = all(rb_e.get("legacy_alias_upgrades") == upgrades for rb_e in reopened_cost_entries)
            same_agg = abs(new_gpu_r - old_gpu) <= 1e-6 and abs(new_cpu_r - old_cpu) <= 1e-3
            if (same_agg
                    and slots_match_proof
                    and prev_synced_upgrades == upgrades
                    and rb_match_upgrades):
                return {
                    "topic": topic, "request": request_id, "idempotent": True,
                    "delta_gpuh": 0.0, "delta_cpu_seconds": 0.0, "spent": state["spent"],
                }
            tail_anchored = ((not prev_synced_upgrades or prev_synced_upgrades == upgrades) and same_agg)
            if not prev_anchor_found and not tail_anchored:
                raise ValueError(
                    f"legacy_alias_upgrades chain does not anchor to previously booked cost "
                    f"(gpu={old_gpu}, cpu={old_cpu})"
                )
            delta_gpu = round(new_gpu_r - old_gpu, 6)
            delta_cpu = round(new_cpu_r - old_cpu, 6)
            if delta_gpu < -1e-6 or delta_cpu < -1e-3:
                raise ValueError("sync-harvest-upgrade forbids decreasing previously booked cost")
            delta_gpu = max(0.0, delta_gpu)
            delta_cpu = max(0.0, delta_cpu)
            spent = state.setdefault("spent", {"gpu_hours": 0.0, "cpu_seconds": 0.0})
            spent["gpu_hours"] = round(float(spent.get("gpu_hours") or 0.0) + delta_gpu, 6)
            spent["cpu_seconds"] = round(float(spent.get("cpu_seconds") or 0.0) + delta_cpu, 6)
            new_cost = {"gpu_hours": new_gpu_r, "cpu_seconds": new_cpu_r}
            overrun = exceeds(state["spent"], effective_budget(state, area=area, repository=self.repository))

            for container_kind, slot_item_name, slot in matched_slots:
                slot["cost"] = new_cost
                slot[proof_key] = proof
                slot_budget = (slot.get("contract") or {}).get("budget")
                if isinstance(slot_budget, dict) and exceeds(new_cost, slot_budget):
                    overrun = True
                if is_science and (has_req_sci or slot.get("receipt") is not None):
                    slot_attempt = slot.get("attempt") or rk.get("attempt_id")
                    if not isinstance(slot_attempt, str) or not re.fullmatch(r"a[1-9]\d*_[a-f0-9]{8}", slot_attempt):
                        raise ValueError(f"invalid attempt_id for upgraded science harvest receipt: {slot_attempt!r}")
                    attempt_dir = (self.repository / rec["request"]).parent / "attempts" / slot_attempt
                    if attempt_dir.resolve() != attempt_dir or not attempt_dir.resolve().is_relative_to(area.resolve()):
                        raise ValueError(f"redirected attempt directory for upgraded science harvest receipt: {attempt_dir}")
                    up_receipt_path = attempt_dir / f"harvest-receipt-upgrade-{len(upgrades):02d}.json"
                    up_payload = {
                        "schema_version": 1,
                        "source": "host_science_harvest_upgrade",
                        "topic": topic,
                        "item": slot_item_name,
                        "request": request_id,
                        "attempt": slot_attempt,
                        "task_ids": meta.get("task_ids") or proof.get("task_ids"),
                        "harvest_status": meta.get("harvest_status") or proof.get("harvest_status"),
                        "artifacts": meta.get("artifacts") or slot.get("artifacts") or [],
                        "cost": new_cost,
                        "previous_receipt": slot.get("receipt"),
                        "legacy_alias_upgrades": upgrades,
                        "proof_harvest_sha256": proof.get("harvest_sha256"),
                    }
                    up_raw = encoded(up_payload)
                    if up_receipt_path.exists():
                        if up_receipt_path.resolve() != up_receipt_path or up_receipt_path.read_bytes() != up_raw:
                            raise ValueError(f"conflicting pre-existing upgraded harvest receipt at {up_receipt_path}")
                    else:
                        immutable(up_receipt_path, up_raw)
                    up_ptr = pointer(self.repository, up_receipt_path)
                    slot["receipt"] = up_ptr
                    if has_req_sci:
                        meta["receipt_sha256"] = up_ptr["sha256"]
                if overrun:
                    slot["budget_overrun"] = True
            if overrun:
                plan_strategy.persist_holds(
                    area, topic, {}, "harvest-upgrade resource overrun requires manual adjudication"
                )
            if has_req_sci or has_req_inf:
                meta["actual_gpuh"] = new_gpu_r
                meta["cpu_seconds"] = new_cpu_r
                meta["budget_overrun"] = bool(meta.get("budget_overrun") or overrun)
                meta["legacy_alias_upgrades"] = upgrades
            for rb_entry in reopened_cost_entries:
                rb_entry["actual_gpuh"] = new_gpu_r
                rb_entry["cpu_seconds"] = new_cpu_r
                rb_entry["budget_overrun"] = bool(rb_entry.get("budget_overrun") or overrun)
                rb_entry["legacy_alias_upgrades"] = upgrades
            return {
                "topic": topic,
                "request": request_id,
                "idempotent": False,
                "delta_gpuh": delta_gpu,
                "delta_cpu_seconds": delta_cpu,
                "spent": state["spent"],
                "budget_overrun": overrun,
            }

    def _validate_readonly_reply(self, area, state, role, packet, reply):
        """Validate a returned read-only plan/accept receipt without mutating state or files."""
        topic = state["pack"]["topic"]
        if role == "plan":
            if not fields(reply, {"role", "packet_sha256", "plan", "strategy", "execution"}):
                raise ValueError("planning reply lacks its exact plan, strategy and execution mapping")
            plan, strategy = planning_fields(packet, reply, state["pack"]["subject"])
            tasks = plan_gate.validate_plan(plan)
            ready = [item for item, task in tasks.items() if task["status"] == "ready"
                     and all(tasks[dep]["status"] == "done" for dep in task["prerequisites"])]
            if not ready:
                raise ValueError("HUB plan has no executable ready items")
            self.execution_contracts(topic, state, plan, tasks, ready, reply["execution"])
            prior = self.previous(state)
            plan_science.admit(plan, tasks, ready, prior, area / "plans" / "acceptance", read_object)
            dataset = [entry["prepare"] for entry in state["history"]]
            with tempfile.TemporaryDirectory() as tmpdir:
                candidate = Path(tmpdir) / "strategy.json"
                candidate.write_bytes(encoded(strategy))
                plan_gate.check_strategy(SimpleNamespace(M=area), plan, tasks, ready, dataset,
                                         prior, repository=self.repository,
                                         exclude_reviewers=self.exclude_reviewers(state), strategy_file=candidate)
        else:
            batch = state["batch"]
            if batch is None:
                raise ValueError("no signed batch to accept")
            if (not fields(reply, {"role", "packet_sha256", "acceptance", "closeout"})
                    or packet["event"] != batch["event"]
                    or not fields(reply["acceptance"], {"evidence", "opportunities", "paths"})
                    or not fields(reply["closeout"], {"dimensions", "versions", "reviews", "resources",
                                                      "goal_shift", "evidence"})):
                raise ValueError("HUB acceptance reply lacks its three-dimensional and path-level closeout")
            event, prepare = batch["event"], batch["prepare"]
            signed = read_object(evidence(self.repository, batch["plan"], [area]))
            record = dict(reply["acceptance"], schema_version=1, code=topic, event=event,
                          plan_id=prepare["plan_id"], hub=state["hub"], generation=state["generation"],
                          plan_stable_sha256=prepare["plan_stable_sha256"])
            if not reference_list(record["evidence"]):
                raise ValueError("acceptance needs original evidence and its formal receipt")
            if "science" in prepare:
                plan_science.merge_acceptance_opportunities(prepare["science"]["opportunities"],
                                                            record["opportunities"])
            else:
                plan_science.opportunities(record["opportunities"])
            plan_science.carry_results(prepare["science"], record["paths"])
            attempted = {task["path_id"] for task in signed["tasks"]
                         if batch["items"].get(task["id"], {}).get("outcome") == "completed"}
            if any(outcome["impact"] != "not_run" and path not in attempted
                   for path, outcome in record["paths"].items()):
                raise ValueError("an unexecuted research path cannot change or consume a scientific judgment")
            raw = encoded(record)
            closeout = dict(reply["closeout"], event=event, acceptance_sha256=digest(raw))
            plan_strategy.advance_history({"subject": prepare["strategy"]["subject"], "closeout": closeout},
                                          (event, prepare), record, digest(raw))

    def recover_readonly(self, topic, request_id, record, due):
        """Replace one expired or schema-invalid read-only request using the exact original packet."""
        with self.transaction(topic) as (area, state):
            rec = state["requests"].get(request_id)
            role = None if rec is None else rec["role"]
            if role not in {"plan", "accept"}:
                raise ValueError("read-only recovery cannot replace an execution request")
            pending = "pending_plan" if role == "plan" else "pending_acceptance"
            if state[pending] != request_id or plan_strategy.stopped(area, topic):
                raise ValueError("recovery requires the current pending request and an unstopped topic")
            self.check_pack(state["pack"], topic)
            self.check_direction(state)
            queue = self.bridge.state_path.parent
            approved_path = f"general_recoveries/{topic}/{request_id}.json"
            if not description(record, {"path", "sha256"}) or record["path"] != approved_path:
                raise ValueError("recovery must reference the original deployed manager approval")
            approval = read_object(evidence(queue, record, [queue / "general_recoveries"]))
            active, manager = self.bridge.lane(state["pack"]["direction"])
            issuer = approval.get("issued_by")
            if (approval.get("status") != "APPROVED"
                    or issuer not in {manager, "controller", "idea-manager"}
                    or not text(issuer) or issuer in {active, state["pack"]["owner"], state["executor"], state["hub"]}
                    or any(approval.get(key) != value for key, value in {
                        "topic": topic, "request": request_id, "role": role, "generation": state["generation"],
                        "request_sha256": rec["request_sha256"], "direction_session": active,
                    }.items())
                    or not text(approval.get("source")) or not text(approval.get("unavailable"))):
                raise ValueError("manager approval does not authorize this exact unavailable reviewer and request")
            packet = read_object(evidence(self.repository, rec["packet"], [area]))
            if packet.pop("request_id") != request_id or packet.pop("role") != role:
                raise ValueError("original read-only packet no longer matches the pending request")
            invalid_reason = None
            try:
                reply_packet, reply, _, _ = self.summary(area, rec, require_delivery=False)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                if (self.repository / rec["request"]).with_name("reply.json").is_file():
                    invalid_reason = str(exc)
            else:
                try:
                    self._validate_readonly_reply(area, state, role, reply_packet, reply)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    invalid_reason = str(exc)
                else:
                    raise ValueError("original reviewer returned a bound receipt; assess it on its original key")
            allow_terminal = bool(invalid_reason)
            observed = self.bridge.expired_readonly(rec, allow_terminal_done=allow_terminal)
            override = (role == "plan" and EARLY.search(packet.get("research_stage") or "")
                        and approval.get("override_analyze_cap") is True
                        and request_id in observed["counted_analyzes"]
                        and set(observed["counted_analyzes"]).issubset(set(state["requests"])))
            replacement = self.arm(area, state, role, packet, due,
                                   {"override_analyze_cap": True} if override else None)
            if self.bridge.expired_readonly(rec, allow_terminal_done=allow_terminal) != observed:
                raise ValueError("original host state changed during recovery; reconcile before replacing")
            replacement["supersedes"] = request_id
            if override:
                replacement["analyze_cap_override"] = True
            rep_record = {"request": replacement["id"], "approval": approval,
                          "authority": record, "observation": observed, "at": timestamp()}
            if invalid_reason:
                rep_record["invalid_receipt_reason"] = invalid_reason
            rec["replacement"] = rep_record
            state[pending] = replacement["id"]
            return replacement

    def accept(self, topic):
        with self.transaction(topic) as (area, state):
            rid, batch = state["pending_acceptance"], state["batch"]
            if rid is None or batch is None:
                raise ValueError("no outstanding formal HUB acceptance request")
            packet, reply, _, receipt = self.summary(area, state["requests"][rid])
            expected = {"role", "packet_sha256", "acceptance", "closeout"}
            if self.local:
                expected.add("continuation")
            if (not fields(reply, expected)
                    or packet["event"] != batch["event"]
                    or not fields(reply["acceptance"], {"evidence", "opportunities", "paths"})
                    or not fields(reply["closeout"], {"dimensions", "versions", "reviews", "resources",
                                                     "goal_shift", "evidence"})):
                raise ValueError("HUB acceptance reply lacks its three-dimensional and path-level closeout")
            event, prepare = batch["event"], batch["prepare"]
            signed = read_object(evidence(self.repository, batch["plan"], [area]))
            record = dict(reply["acceptance"], schema_version=1, code=topic, event=event,
                          plan_id=prepare["plan_id"], hub=state["hub"], generation=state["generation"],
                          plan_stable_sha256=prepare["plan_stable_sha256"])
            if self.local:
                from general_local import validate_continuation
                validate_continuation(reply["continuation"])
            if not reference_list(record["evidence"]):
                raise ValueError("acceptance needs original evidence and its formal receipt")
            if "science" in prepare:
                plan_science.merge_acceptance_opportunities(prepare["science"]["opportunities"],
                                                            record["opportunities"])
            else:
                plan_science.opportunities(record["opportunities"])
            plan_science.carry_results(prepare["science"], record["paths"])
            for item, slot in batch["items"].items():
                if slot["status"] == "reported":
                    request = state["requests"][slot["request"]]
                    attempt = (self.repository / request["request"]).parent / "attempts" / slot["attempt"]
                    for artifact in slot["artifacts"]:
                        evidence(self.repository, artifact, [scoped(self.repository, slot["workdir"]), attempt])
                    evidence(self.repository, slot["receipt"], [area])
            attempted = {task["path_id"] for task in signed["tasks"]
                         if batch["items"].get(task["id"], {}).get("outcome") == "completed"}
            if any(outcome["impact"] != "not_run" and path not in attempted
                   for path, outcome in record["paths"].items()):
                raise ValueError("an unexecuted research path cannot change or consume a scientific judgment")
            if self.local and not any(item.get("outcome") == "completed" for item in batch["items"].values()):
                if any(row.get("kind") == "research" for row in reply["closeout"]["versions"]):
                    raise ValueError("an unexecuted batch cannot consume a research version")
            acceptance_file = area / "plans" / "acceptance" / f"{event}.json"
            raw = encoded(record)
            closeout = dict(reply["closeout"], event=event, acceptance_sha256=digest(raw))
            plan_strategy.advance_history({"subject": prepare["strategy"]["subject"], "closeout": closeout},
                                          (event, prepare), record, digest(raw))
            immutable(acceptance_file, raw)
            state["accepted"] = {"event": event, "prepare": prepare,
                                 "acceptance": {"event": event, "sha256": digest(raw)}, "closeout": closeout,
                                 "research_stage": batch["research_stage"]}
            state["history"].append({"event": event, "prepare": prepare, "receipt": receipt,
                                     "acceptance": pointer(self.repository, acceptance_file),
                                     "items": batch["items"], "closeout": closeout})
            if self.local:
                state["history"][-1]["continuation"] = reply["continuation"]
            state["batch"] = state["pending_acceptance"] = None
            if state.get("pending_generation"):
                state["generation"] = state.pop("pending_generation")
            return state["accepted"]

    def hold(self, topic, record):
        area = self.path(topic)
        if not (area / "state.json").is_file() or not fields(record, {"signals", "stop_reason"}):
            raise ValueError("hold requires a registered topic and a scoped signal/stop record")
        if record["stop_reason"] is not None and not text(record["stop_reason"]):
            raise ValueError("missing formal strategic stop reason")
        signals = plan_strategy.signal_map(record["signals"])
        plan_strategy.persist_holds(area, topic, signals, record["stop_reason"])
        return {"topic": topic, "triggers": signals, "trigger_sha256": fingerprint(signals)}

    def strategy(self, topic, research=None):
        area = self.path(topic)
        state = read_object((area / "state.json").read_bytes())
        accepted, batch = state["accepted"], state["batch"]
        if batch:
            frozen = batch["prepare"]["strategy"]
            history = frozen["history"]
        elif accepted:
            frozen = accepted["prepare"]["strategy"]
            plan = {"subject": frozen["subject"], "closeout": accepted["closeout"]}
            raw = (area / "plans" / "acceptance" / (accepted["event"] + ".json")).read_bytes()
            if digest(raw) != accepted["acceptance"]["sha256"]:
                raise ValueError("accepted research evidence changed")
            history = plan_strategy.advance_history(plan, self.previous(state), read_object(raw), digest(raw))
        else:
            frozen, history = {"subject": state["pack"]["subject"]}, plan_strategy.initial_history()
        subject = frozen["subject"] if research is None else research.get("subject")
        if (not description(subject, SUBJECT)
                or any(subject[key] != state["pack"]["subject"][key]
                       for key in ("idea", "hypothesis_id", "original_endpoint", "target", "scope"))):
            raise ValueError("diagnostic subject must stay within the original authorized question and scope")
        active = plan_strategy.triggers(area, topic, {"signals": []}, history, read_object)
        subject_hash, trigger_hash = fingerprint(subject), fingerprint(active)
        lines = [f"Subject-SHA256: {subject_hash}"]
        if active:
            lines.append(f"Trigger-SHA256: {trigger_hash}")
        return {"topic": topic, "subject": subject, "subject_sha256": subject_hash, "agy_binding": lines,
                "triggers": active, "trigger_sha256": trigger_hash, "stopped": plan_strategy.stopped(area, topic)}

    def rebind(self, topic, record):
        with self.transaction(topic, shared=True) as (area, state):
            in_flight = bool(state["batch"] or state["pending_plan"] or state["pending_acceptance"])
            self.check_pack(state["pack"], topic)
            queue = self.bridge.state_path.parent
            if record.get("path") != f"general_handoffs/{topic}.json":
                raise ValueError("handoff must reference the original deployed manager/controller record")
            raw = evidence(queue, record, [queue / "general_handoffs"])
            approved = read_object(raw)
            previous = self.direction_session(state)
            new = approved.get("to")
            active, manager = self.bridge.lane(state["pack"]["direction"])
            if (approved.get("status") != "APPROVED" or approved.get("topic") != topic
                    or approved.get("owner") != state["pack"]["owner"] or approved.get("from") != previous
                    or not text(approved.get("source"))
                    or approved.get("issued_by") not in {"controller", "idea-manager", manager}
                    or not text(approved.get("issued_by"))
                    or approved["issued_by"] in {previous, new, state["pack"]["owner"]}
                    or not text(new) or new == previous or active != new):
                raise ValueError("session handoff original does not authorize the continuing role")
            entry = {"to": new, "from": previous, "evidence": record}
            if in_flight:
                entry["in_flight"] = True
            state["handoffs"].append(entry)
            next_generation = f"{topic}-{len(state['handoffs']) + 1}"
            if in_flight:
                state["pending_generation"] = next_generation
            else:
                state.pop("pending_generation", None)
                state["generation"] = next_generation
            result = {"topic": topic, "hub": state["hub"], "owner": state["executor"],
                      "generation": state["generation"], "session": new, "in_flight": in_flight}
            if in_flight:
                result["pending_generation"] = next_generation
            return result

    def amend_budget(self, topic, record):
        """Append an immutable manager-approved budget amendment without mutating registration or scope."""
        with self.transaction(topic, shared=True) as (area, state):
            pack = state["pack"]
            self.check_pack(pack, topic)
            self.check_direction(state)
            if plan_strategy.stopped(area, topic):
                raise ValueError("stopped topic cannot amend budget")
            if self.strategy(topic)["triggers"]:
                raise ValueError("topic with active strategic red-light triggers cannot amend budget")
            result_path = area / "codex_result.json"
            if result_path.is_file():
                res_obj = read_object(result_path.read_bytes())
                if res_obj.get("outcome") in {"stopped", "completed"}:
                    raise ValueError(f"closed topic with outcome={res_obj.get('outcome')!r} cannot amend budget")

            queue = self.bridge.state_path.parent
            if (not description(record, {"path", "sha256"})
                    or not record["path"].startswith(f"general_budget_amendments/{topic}/")):
                raise ValueError(
                    "amend-budget requires a deployed manager approval under general_budget_amendments/<topic>/"
                )
            approval = read_object(evidence(queue, record, [queue / "general_budget_amendments"]))
            active, manager = self.bridge.lane(pack["direction"])
            issuer = approval.get("issued_by")
            reg_sha = digest((area / "registration.json").read_bytes())
            ev_field = approval.get("evidence")
            ev_ok = (text(ev_field) if isinstance(ev_field, str)
                     else (isinstance(ev_field, list) and bool(ev_field) and all(text(x) or isinstance(x, dict) for x in ev_field)))
            if (approval.get("status") != "APPROVED"
                    or issuer not in {manager, "controller", "idea-manager"}
                    or not text(issuer) or issuer in {active, pack["owner"], state["executor"], state["hub"]}
                    or approval.get("topic") != topic
                    or approval.get("owner") != pack["owner"]
                    or approval.get("direction_session") != active
                    or approval.get("generation") != state["generation"]
                    or approval.get("registration_sha256") != reg_sha
                    or approval.get("scope_sha256") != pack["scope"]["sha256"]
                    or not text(approval.get("source")) or not ev_ok):
                raise ValueError("budget amendment original does not validly bind this topic, owner, session, and registration")

            existing = list(state.get("budget_amendments") or [])
            # Verify existing immutable chain integrity before accepting a new amendment
            cur_budget, cur_cap = verify_budget_amendments(area, self.repository, state)
            seq = approval.get("amendment_seq")
            if type(seq) is not int or seq < 1:
                raise ValueError("amendment_seq must be a positive integer")
            if seq <= len(existing):
                prev_entry = existing[seq - 1]
                # Content-digest idempotency (independent of path alias)
                if prev_entry["record"]["sha256"] == record["sha256"]:
                    return {
                        "topic": topic, "amendment_seq": seq,
                        "effective_budget": cur_budget,
                        "effective_cost_cap": cur_cap,
                        "record": prev_entry["record"], "idempotent": True,
                    }
                raise ValueError(f"conflicting budget amendment digest for existing amendment_seq={seq}")
            if seq != len(existing) + 1:
                raise ValueError(f"amendment_seq must be {len(existing) + 1}, got {seq}")

            expected_prev_sha = existing[-1]["record"]["sha256"] if existing else None
            if approval.get("previous_amendment_sha256") != expected_prev_sha:
                raise ValueError("previous_amendment_sha256 does not match the immutable amendment chain")

            prev_budget = resources(approval.get("previous_budget"))
            if prev_budget != cur_budget:
                raise ValueError("previous_budget does not match the current effective topic budget")
            new_budget = resources(approval.get("new_budget"))
            if any(new_budget[k] < cur_budget[k] for k in RESOURCES) or not any(new_budget[k] > cur_budget[k] for k in RESOURCES):
                raise ValueError("new_budget must be finite, monotonic non-decreasing, and strictly expand at least one resource")

            scope_amend = approval.get("scope_cost_cap_amendment")
            new_cap = cur_cap
            if scope_amend is not None:
                if (not isinstance(scope_amend, dict)
                        or scope_amend.get("status") != "APPROVED"
                        or scope_amend.get("scope_sha256") != pack["scope"]["sha256"]
                        or not number(scope_amend.get("new_cost_cap"))
                        or float(scope_amend["new_cost_cap"]) < cur_cap
                        or not text(scope_amend.get("reason"))):
                    raise ValueError("invalid scope_cost_cap_amendment record")
                new_cap = float(scope_amend["new_cost_cap"])
            if new_budget["gpu_hours"] > new_cap:
                raise ValueError(
                    f"new_budget gpu_hours ({new_budget['gpu_hours']}) exceeds effective scope plan.cost_cap ({new_cap}); "
                    "include an approved scope_cost_cap_amendment raising new_cost_cap"
                )

            # Reject budget amendments while any execution is in-flight, uncollected, active in GPU queue, or has unknown cost.
            cur_batch = state.get("batch")
            if cur_batch:
                uncollected = [
                    k for k, slot in (cur_batch.get("items") or {}).items()
                    if slot.get("status") in {"requested", "started"}
                ]
                if uncollected:
                    raise ValueError(f"cannot amend budget while batch items are uncollected/in-flight: {uncollected}")
            has_exec_reqs = any((r or {}).get("role") == "execution" for r in (state.get("requests") or {}).values())
            bstate = self.bridge.state(required=bool(state.get("requests")))
            for rk, row in (bstate.get("by_request_key") or {}).items():
                if row.get("topic") != topic:
                    continue
                if row.get("status") == "running":
                    raise ValueError(f"cannot amend budget while Bridge request {rk} is running")
                req_rec = state["requests"].get(rk) or {}
                c = req_rec.get("contract") or {}
                is_paid = bool(c.get("allow_gpu") or c.get("allow_write") or row.get("kind") in ("branch_run", "validate"))
                if is_paid and row.get("status") == "reconcile_needed":
                    raise ValueError(f"cannot amend budget while execution request {rk} has unreconciled cost")
                if is_paid and row.get("status") == "done" and row.get("actual_gpuh") is None:
                    raise ValueError(f"cannot amend budget while done execution request {rk} has unknown actual_gpuh")
            gpu_path = queue / "gpu_tasks.json"
            if has_exec_reqs and not gpu_path.is_file():
                raise ValueError("original GPU queue state is missing; cannot verify zero in-flight GPU work before amend-budget")
            if gpu_path.is_file():
                tasks = read_object(gpu_path.read_bytes()).get("tasks") or []
                for row in tasks:
                    if row.get("topic") != topic:
                        continue
                    if row.get("status") in {"pending", "queued", "running", "allocating"} or row.get("reconcile_needed") is True:
                        raise ValueError(f"cannot amend budget while GPU queue task {row.get('id')} is active or needs reconciliation")

            archive_path = area / "budget_amendments" / f"b{seq:02d}.json"
            if archive_path.is_file():
                # Crash-recovery idempotent replay: reuse previously archived immutable record if digest matches.
                prev_arch = read_object(archive_path.read_bytes())
                if (prev_arch.get("seq") != seq
                        or prev_arch.get("record", {}).get("sha256") != record["sha256"]
                        or prev_arch.get("previous_budget") != cur_budget
                        or prev_arch.get("new_budget") != new_budget):
                    raise ValueError(f"conflicting pre-existing budget amendment archive at {archive_path.name}")
                entry = prev_arch
            else:
                entry = {
                    "seq": seq, "at": timestamp(), "issued_by": issuer,
                    "previous_budget": cur_budget, "new_budget": new_budget,
                    "previous_amendment_sha256": expected_prev_sha,
                    "record": record, "source": approval["source"], "evidence": ev_field,
                }
                if scope_amend is not None:
                    entry["scope_cost_cap_amendment"] = scope_amend
                immutable(archive_path, encoded(entry))
            existing.append(entry)
            state["budget_amendments"] = existing
            return {
                "topic": topic, "amendment_seq": seq,
                "effective_budget": new_budget,
                "effective_cost_cap": new_cap,
                "record": record, "idempotent": False,
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register = actions.add_parser("register")
    register.add_argument("--pack", type=Path, required=True)
    for name in ("status", "strategy", "handoff", "reopen-handoff", "ops-recover", "amend-budget", "plan-request", "sign", "execution-request", "dispatch", "start",
                 "collect", "collect-harvest", "sync-harvest-upgrade", "acceptance-request", "accept", "hold", "rebind", "reconcile", "recover-readonly"):
        command = actions.add_parser(name)
        command.add_argument("topic")
        if name in ("handoff", "reopen-handoff", "ops-recover", "plan-request", "execution-request", "acceptance-request", "recover-readonly"):
            command.add_argument("--due", required=True)
        if name == "ops-recover":
            command.add_argument("--reason", required=True)
            command.add_argument("--zero-side-effect-verified", action="store_true", default=False)
        if name in ("handoff", "reopen-handoff", "plan-request"):
            command.add_argument("--research", type=Path, required=True)
            command.add_argument("--extra-evidence", action="append", default=None)
        if name == "plan-request":
            command.add_argument("--record", type=Path, default=None)
        if name == "reopen-handoff":
            command.add_argument("--record", type=Path, required=True)
            command.add_argument("--close-unstarted-to-accept", action="store_true", default=False)
        if name == "strategy":
            command.add_argument("--research", type=Path)
        if name == "execution-request":
            command.add_argument("--item", required=True)
            command.add_argument("--record", type=Path, default=None)
        if name == "start":
            command.add_argument("--request", required=True)
            command.add_argument("--attempt", required=True)
        if name in ("reconcile", "collect-harvest", "sync-harvest-upgrade", "dispatch", "recover-readonly"):
            command.add_argument("--request", required=True)
        if name == "reconcile":
            command.add_argument("--record", type=Path, default=None)
            command.add_argument("--harvest-reconciled", action="store_true")
        if name == "acceptance-request":
            command.add_argument("--close-unstarted", action="store_true")
        if name in ("hold", "rebind", "recover-readonly", "amend-budget"):
            command.add_argument("--record", type=Path, required=True)
    options = vars(parser.parse_args(argv))
    action = options.pop("action")
    try:
        controller = Controller()
        for key in ("pack", "research", "record"):
            if key in options and options[key] is not None:
                raw_path = options[key]
                raw_bytes = raw_path.read_bytes()
                parsed = read_object(raw_bytes)
                if (key == "record" and isinstance(parsed, dict)
                        and parsed.get("status") == "APPROVED" and "path" not in parsed):
                    qroot = controller.bridge.state_path.parent.resolve()
                    rpath = raw_path.resolve()
                    try:
                        rel_rec = rpath.relative_to(qroot).as_posix()
                    except ValueError:
                        rel_rec = None
                    if rel_rec:
                        parsed = {"path": rel_rec, "sha256": digest(raw_bytes)}
                options[key] = parsed
        if "request" in options:
            options["request_id"] = options.pop("request")
        result = getattr(controller, action.replace("-", "_"))(**options)
        print(encoded({"ok": True, "result": result}).decode(), end="")
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(encoded({"ok": False, "reason": str(exc)}).decode(), end="")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
