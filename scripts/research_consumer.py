#!/usr/bin/env python3
"""Local request consumer, batch orchestrator, incoming result extractor, and version-bound write dispatcher.

Bridges `scripts/research_batch.py` (stage state machine & evidence gates) with real local execution:
  1. `survey`         : Read-only candidate dedup (against live L0 tombstones) + mechanism-first ranking (0 training / 0 queue).
  2. `audit-incoming` : Read-only field extraction & gate verification from existing dirs/JSONs/logs -> 8-line Result Cards.
  3. `run-batch`      : Continuous non-blocking batch exploration loop:
                        - Pool deduplication & automatic slot backfill when an item finishes, fails, or waits on review;
                        - Idempotent stage request claiming (`<stage>.claim.json` + `.sent`) & crash/restart reconciliation
                          (promotes already-landed disk artifacts with 0 duplicate paid dispatches; isolates failed workers);
                        - Dual-channel versioned review outbox (`review_queue.json` + sanitized `evidence.json` + hub UUID lookup);
                        - Single-item lane retirement (`--retire`) and 1-screen `BATCH_SUMMARY.md` + per-item `RESULT_CARD.md`.
  4. `write-selected` : Explicit multi-idea write delegation (`--ideas A,B --scope outline|draft|revise`):
                        - Automatically resolves frozen `WRITE_CANDIDATE` versions & SHA-256 tokens without manual token pasting;
                        - Re-verifies `preflight(final=True)` & underlying raw JSONs before binding immutable grants;
                        - Zero requests and zero file writes for any unchosen candidate; never auto-runs full `P-Accept evaluate`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import tier1_harness as harness  # noqa: E402
from scripts import audit_preflight as ap  # noqa: E402
from scripts import research_batch as batch  # noqa: E402
from scripts.offline_queue import wait_job_done as queue  # noqa: E402

PAID_STAGES = ("probe", "pilot", "result")
JARGON_STOPWORDS = {
    "vla", "embodied", "robot", "robotic", "robotics", "novel", "adaptive", "neural",
    "framework", "network", "module", "method", "ours", "system", "model", "learning",
}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _de_jargon_signature(row: dict[str, Any]) -> str:
    """Strip buzzwords to build a mechanism collision fingerprint."""
    brief = row.get("brief") if isinstance(row.get("brief"), dict) else {}
    parts = [
        str(brief.get("loss") or ""),
        str(brief.get("baseline") or ""),
        str(brief.get("falsifier") or ""),
        str(brief.get("gap") or ""),
        str(row.get("topic") or ""),
    ]
    raw = " ".join(parts).lower()
    tokens = [
        t for t in re.findall(r"[a-z0-9\u4e00-\u9fff]+", raw)
        if t not in JARGON_STOPWORDS
    ]
    if not tokens:
        return str(row.get("id") or "").strip().upper()
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:20]


def load_l0_tombstones(repo_root: Path | None = None) -> list[dict[str, str]]:
    base = repo_root or ROOT
    ledger_p = base / "docs" / "ideas" / "master_idea_ledger.json"
    if not ledger_p.is_file():
        return []
    try:
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    except Exception:
        return []
    out: list[dict[str, str]] = []
    for item in ledger.get("ideas", []):
        lvl = str(item.get("evidence_level") or "").upper()
        if lvl.startswith("L0"):
            out.append({
                "id": str(item.get("id") or ""),
                "title": str(item.get("name") or item.get("title") or ""),
                "summary": str(item.get("verdict") or item.get("sac_flags") or "")[:200],
            })
    return out


def _evidence_rank(row: dict[str, Any]) -> tuple:
    brief = row.get("brief") if isinstance(row.get("brief"), dict) else {}
    missing = sum(not batch.present(brief.get(k)) for k in batch.BRIEF)
    return (missing, not batch.present(brief.get("prior")), brief.get("covered") is not False, str(row.get("id")))


def deduplicate_candidates(rows: list[dict[str, Any]], repo_root: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate by ID, de-jargoned mechanism fingerprint and L0 tombstone ID.

    Input order never decides who survives: within one mechanism group the best-evidenced row stays.
    """
    tombstones = {t["id"].upper(): t for t in load_l0_tombstones(repo_root)}
    dropped: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    versions: dict[str, set[str]] = {}
    for row in rows:
        iid = str(row.get("id") or "").strip().upper()
        versions.setdefault(iid, set()).add(str(row.get("version") or "v1").strip())
    for row in rows:
        iid = str(row.get("id") or "").strip().upper()
        if not iid:
            dropped.append({"id": "?", "reason": "missing_id"})
            continue
        row = dict(row, id=iid, version=str(row.get("version") or "v1").strip())
        if iid and len(versions[iid]) > 1:
            dropped.append({"id": iid, "reason": f"version_conflict:{','.join(sorted(versions[iid]))}"})
            continue
        if iid in tombstones and not row.get("allow_reopen"):
            dropped.append({"id": iid, "reason": f"l0_tombstone_collision:{tombstones[iid]['title'][:80]}"})
            continue
        if iid in by_id:
            keep, drop = sorted([by_id[iid], row], key=_evidence_rank)
            by_id[iid] = keep
            dropped.append({"id": iid, "reason": f"duplicate_id:{iid}"})
            continue
        by_id[iid] = row
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in by_id.values():
        sig = _de_jargon_signature(row) if (row.get("topic") or row.get("brief")) else "id:" + row["id"]
        groups.setdefault(sig, []).append(row)
    kept: list[dict[str, Any]] = []
    for members in groups.values():
        members.sort(key=_evidence_rank)
        kept.append(members[0])
        for other in members[1:]:
            dropped.append({"id": other["id"], "reason": f"duplicate_mechanism_of:{members[0]['id']}"})
    kept.sort(key=batch.rank_key)
    dropped.sort(key=lambda d: d["id"])
    return kept, dropped


def render_result_card_md(card_obj: dict[str, Any], work_obj: dict[str, Any] | None = None) -> str:
    """Render standard 8-line Result Card per docs/RESULT_CARD.md."""
    w = work_obj or {}
    iid = card_obj.get("id", "?")
    ver = card_obj.get("version") or w.get("version") or "未知"
    decision = card_obj.get("decision", "HOLD")
    reason = card_obj.get("reason", "未知")
    exp_str = card_obj.get("expectation", "未知")
    useful_str = card_obj.get("useful", "未知")
    axis = card_obj.get("axis") or "未知"
    unit = card_obj.get("unit") or "未知"
    target = card_obj.get("target", "未知")
    minimum = card_obj.get("minimum", "未知")
    est = card_obj.get("estimate", "未知")
    ci = card_obj.get("ci", "未知")
    worst = card_obj.get("worst") or "未知"
    evidence = card_obj.get("evidence") or "未知"
    objection = card_obj.get("objection") or "未知"
    actual_cost = card_obj.get("actual_cost", w.get("result", {}).get("cost", w.get("pilot", {}).get("cost", "未知")))
    cost_cap = card_obj.get("cost", w.get("plan", {}).get("cost_cap", "未知"))
    split = w.get("plan", {}).get("split", "未知")
    guard = w.get("plan", {}).get("guard", "未知")
    guard_ok = w.get("result", {}).get("guard_ok", "未知")
    report = card_obj.get("report") or w.get("checks", {}).get("report") or "未知"
    token = card_obj.get("token") or "-"
    missing = card_obj.get("missing") or []
    one_test = card_obj.get("test") or {}

    if decision == "ONE_TEST" and one_test:
        step7 = (
            f"唯一补测：{one_test.get('test')}（成本上限 <= {one_test.get('cost_cap')} GPUh；"
            f"若通过：{one_test.get('if_pass')}；若失败：{one_test.get('if_fail')}）"
        )
    else:
        step7 = "无（无需补测）"

    lines = [
        f"# 实验结果卡 · {iid}@{ver}",
        "",
        f"1. 冷水四问 | 主轴 {axis} 净效应={est} {unit}（95% CI={ci}），基线对照={card_obj.get('baseline', '未知')}，最差切片={worst}，独立划分={split}。",
        f"2. 结论 | {iid}@{ver}，预期判定={exp_str}，实用价值={useful_str}，裁决=`{decision}`，核心理由：{reason}。",
        f"3. 算账 | 主指标={axis}（{unit}，越大越好），事前预期={target} -> 实测={est} {ci}，最低有用值={minimum}，护栏={guard}（通过={guard_ok}），成本={actual_cost}/{cost_cap} GPUh。",
        f"4. 价值 | 损失场景={card_obj.get('loss', '未知')}；最强近邻={card_obj.get('prior', '未知')}；新增可测差异={card_obj.get('gap', '未知')}。",
        f"5. 证据 | 划分={split}，最差切片={worst}，原始定位=`{evidence}`，独立复核报告=`{report}`。",
        f"6. 反方 | 最强拒稿理由：{objection}；预设最便宜证伪={card_obj.get('falsifier', '未知')}。",
        f"7. 决策 | {step7}",
        f"8. 交接 | token=`{token}`，缺项={missing if missing else '无'}，写作未启动（仅给推荐，不代替用户选择）。",
        "",
    ]
    return "\n".join(lines)


def render_batch_summary_md(
    cards: list[dict[str, Any]],
    *,
    waiting_items: list[dict[str, Any]],
    isolated_errors: list[dict[str, Any]],
    dropped: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> str:
    """Render concise 1-screen user-facing summary per Section III.3 & VI.3."""
    write_cands = [c for c in cards if c.get("decision") == "WRITE_CANDIDATE"]
    one_tests = [c for c in cards if c.get("decision") == "ONE_TEST"]
    holds = [c for c in cards if c.get("decision") == "HOLD"]
    stops = [c for c in cards if c.get("decision") == "STOP"]

    # Rank only inside one (axis, unit) group. Different units or axes are listed side by side, never mixed.
    def _lo(c):
        ci = c.get("ci")
        return ci[0] if isinstance(ci, list) and len(ci) == 2 and batch.number(ci[0]) else -math.inf
    write_cands.sort(key=lambda c: (str(c.get("axis") or ""), str(c.get("unit") or ""), -_lo(c), c.get("actual_cost", 1e9), c["id"]))
    one_tests.sort(key=lambda c: float((c.get("test") or {}).get("cost_cap", 1e9)))

    out = ["# 批次探索与审核一屏汇总", ""]
    out.append("## 1. 最值得写的候选（`WRITE_CANDIDATE` · 默认未启动写作；只在同主轴同单位内排序）")
    if write_cands:
        group = None
        for c in write_cands:
            g = (str(c.get("axis") or "未知主轴"), str(c.get("unit") or "?"))
            if g != group:
                group = g
                out.append(f"- **{g[0]} · {g[1]}**（组内按区间下界排序，组间不比较）")
            out.append(
                f"- [{c.get('axis') or '未知主轴'} · {c.get('unit') or '?'}] **`{c['id']}@{c.get('version','v1')}`** | 实测 `{c.get('estimate')} {c.get('unit','')}` "
                f"(95% CI `{c.get('ci')}`, 预期判定: {c.get('expectation')}, 实用性: {c.get('useful')}) | "
                f"近邻锚点: {c.get('prior')} | 成本: `{c.get('actual_cost', '-')}` GPUh"
            )
    else:
        out.append("- 当前无达标 `WRITE_CANDIDATE`。")

    out.append("\n## 2. 最强拒稿风险与最差切片")
    risk_targets = write_cands + one_tests + holds[:2]
    if risk_targets:
        for c in risk_targets:
            out.append(
                f"- **`{c['id']}`** (`{c['decision']}`) | 最强反方质疑: {c.get('objection') or c.get('reason')} | "
                f"最差条件: {c.get('worst') or '未知'}"
            )
    else:
        out.append("- 全部课题已由前置反例/撞车止损。")

    out.append("\n## 3. 最便宜的下一步（`ONE_TEST` 单项补测与待办）")
    if one_tests:
        for c in one_tests:
            t = c.get("test") or {}
            out.append(
                f"- **`{c['id']}@{c.get('version','v1')}`** | 唯一补测: `{t.get('test')}` | "
                f"封顶 `<= {t.get('cost_cap')} GPUh` | 成: {t.get('if_pass')} / 败: {t.get('if_fail')}"
            )
    else:
        out.append("- 当前无待决 `ONE_TEST` 单项补测。")

    out.append("\n## 4. 需要用户决策的事项")
    decisions_needed: list[str] = []
    if write_cands:
        ids_str = ", ".join(c["id"] for c in write_cands)
        decisions_needed.append(f"是否授权写稿：从候选 `[{ids_str}]` 中点名具体课题及写作范围（`outline` / `draft` / `revise`），系统将自动绑定版本与哈希。")
    if one_tests:
        ot_str = ", ".join(f"{c['id']}(<={c['test']['cost_cap']} GPUh)" for c in one_tests)
        decisions_needed.append(f"是否批准单项补测：`[{ot_str}]`。")
    if holds:
        h_str = ", ".join(f"{c['id']}({c.get('reason')})" for c in holds)
        decisions_needed.append(f"暂挂补证或放弃（`HOLD`）：`[{h_str}]`。")
    if isolated_errors:
        e_str = ", ".join(f"{e['id']}({e['error'][:60]})" for e in isolated_errors)
        decisions_needed.append(f"执行器异常待人工/运维核查（已防重派隔离）：`[{e_str}]`。")
    if not decisions_needed:
        decisions_needed.append("无需人工介入。")
    for d in decisions_needed:
        out.append(f"- {d}")

    out.append("\n## 5. 批次漏斗与防伪统计")
    out.append(
        f"- 交卡总数: `{len(cards)}` (`WRITE_CANDIDATE={len(write_cands)}`, `ONE_TEST={len(one_tests)}`, "
        f"`HOLD={len(holds)}`, `STOP={len(stops)}`) | 去重淘汰: `{len(dropped)}` | "
        f"等待中: `{len(waiting_items)}` | 异常隔离: `{len(isolated_errors)}`"
    )
    out.append(
        f"- 阶段进入/完成: `{json.dumps(metrics.get('stage_entered', {}), ensure_ascii=False)}` / "
        f"`{json.dumps(metrics.get('stage_completed', {}), ensure_ascii=False)}`"
    )
    out.append(
        f"- 重复付费派单数: `{metrics.get('duplicate_paid_dispatches', 0)}` | "
        f"崩溃对账零重派恢复数: `{metrics.get('recovered_from_disk', 0)}` | "
        f"拦截旧版迟到审稿数: `{metrics.get('stale_reviews_blocked', 0)}` | "
        f"未授权写作数: `{metrics.get('unauthorized_writes', 0)}`"
    )
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Read-only incoming extractor (`audit-incoming`)
# ---------------------------------------------------------------------------
def extract_incoming_record(target: Path, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Read-only extraction of verifiable fields from JSONL, experiment directory, JSON, or raw log/text."""
    base = repo_root or ROOT
    if target.is_file() and target.suffix.lower() == ".jsonl":
        rows = []
        for idx, ln in enumerate(target.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ln.strip():
                obj = json.loads(ln)
                obj.setdefault("id", f"INCOMING-{idx:02d}")
                rows.append(obj)
        return rows

    if target.is_dir():
        iid = target.name.upper().replace("_", "-")
        manifest_p = target / "audit_manifest.json"
        nov_p = target / "novelty_audit_log.json"
        provenance_notes: list[str] = []
        manifest: dict[str, Any] = {}
        if manifest_p.is_file():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            iid = str(manifest.get("idea_id") or iid).upper()
            provenance_notes.append("audit_manifest=实测")
        else:
            provenance_notes.append("audit_manifest=缺失")

        with ap.patch_root(base) if hasattr(ap, "patch_root") else _patch_attr(ap, "ROOT", base):
            rep = ap.audit_dir(target, strict=True)
        gate_failures = rep.errors + [w for w in rep.warns if w.startswith(("[G5]", "[G6]", "[G8]", "[G14]", "[G34]"))]

        nov_ok = False
        prior_str = "未知"
        gap_str = "未知"
        if nov_p.is_file():
            nov = json.loads(nov_p.read_text(encoding="utf-8"))
            nov_ok = nov.get("verdict") in ("GREEN", "YELLOW")
            hits = nov.get("hits") or nov.get("closest_papers") or []
            if hits and isinstance(hits[0], dict):
                prior_str = f"{hits[0].get('id','?')} {hits[0].get('title','')[:60]}".strip()
                gap_str = str(hits[0].get("delta_boundary") or "未知")

        headlines = manifest.get("headlines") if isinstance(manifest.get("headlines"), list) else []
        est = None
        unit = "未知"
        src = "未知"
        h_name = ""
        if headlines and isinstance(headlines[0], dict):
            h0 = headlines[0]
            h_name = str(h0.get("name") or "headline")
            unit = str(h0.get("unit") or "pct")
            if isinstance(h0.get("method_sr"), (int, float)) and isinstance(h0.get("baseline_sr"), (int, float)):
                est = float(h0["method_sr"]) - float(h0["baseline_sr"])
                if unit == "fraction":
                    est *= 100.0
                unit = "pp"
            elif isinstance(h0.get("method_sr"), (int, float)):
                est = float(h0["method_sr"])
            src = f"{h0.get('json_path', '')}#{h_name}"

        row: dict[str, Any] = {
            "id": iid,
            "version": "incoming",
            "_extraction_provenance": provenance_notes,
            "_preflight_failures": gate_failures,
            "brief": {
                "loss": str(manifest.get("title") or "未知"),
                "prior": prior_str,
                "gap": gap_str,
                "baseline": str(headlines[0].get("baseline_name") if headlines else "未知"),
                "falsifier": "未知",
                "covered": False if nov_ok else None,
            },
            "plan": {
                "axis": h_name or "未知",
                "unit": unit,
                "guard": "未知",
                "stop": "未知",
                "split": "未知",
            },
            "result": {
                "headline": h_name,
                "estimate": est,
                "source": src,
                "worst": "未知",
            },
            "checks": {
                "objection": gate_failures[0] if gate_failures else "独立留出区间与事前预测缺失（仅只读提取现有文件）",
            },
        }
        return [row]

    if target.is_file() and target.suffix.lower() == ".json":
        obj = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "brief" in obj and "id" in obj:
            return [obj]
        return [{
            "id": target.stem.upper().replace("_", "-")[:32],
            "version": "incoming",
            "_extraction_provenance": ["raw_json=实测", "pre_registration=缺失"],
            "result": {"source": str(target), "estimate": obj.get("delta_net_pp") if isinstance(obj, dict) else None},
        }]

    # Raw text / log / screenshot transcript
    txt = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    m_sr = re.search(r"([+-]?\d+(?:\.\d+)?)\s*pp", txt)
    return [{
        "id": target.stem.upper().replace("_", "-")[:32] if target.name else "LOG-SNIPPET",
        "version": "snippet",
        "_extraction_provenance": ["log_text=转述", "raw_json=缺失", "checks=缺失"],
        "result": {
            "estimate": float(m_sr.group(1)) if m_sr else None,
            "source": str(target) if target.is_file() else "未知",
        },
    }]


class _patch_attr:
    def __init__(self, obj: Any, attr: str, val: Any):
        self.obj, self.attr, self.val = obj, attr, val
        self.old = getattr(obj, attr)

    def __enter__(self):
        setattr(self.obj, self.attr, self.val)

    def __exit__(self, *_):
        setattr(self.obj, self.attr, self.old)


# ---------------------------------------------------------------------------
# Subprocess stage worker entrypoint (runs with isolated AUTO_RESEARCH_MODE)
# ---------------------------------------------------------------------------
def _execute_sim_stage(payload: dict[str, Any], sim_spec: dict[str, Any], work_root: Path) -> dict[str, Any]:
    """Simulated compute/audit backend that writes REAL files on disk so every gate runs for real."""
    action = payload["action"]
    item = payload["item"]
    iid = item["id"]
    spec = sim_spec.get("ideas", {}).get(iid, {})
    stage_cfg = spec.get(action, {})

    if stage_cfg.get("crash_after_disk_stage"):
        # Simulate "artifact landed on disk, then worker crashed before delivering receipt notification"
        staged_p = Path(payload["staged_receipt_path"])
        real_receipt = dict(_build_sim_stage_artifacts_and_receipt(action, item, spec, work_root), key=payload["key"])
        atomic_write_json(staged_p, real_receipt)
        sys.exit(99)

    if stage_cfg.get("fail_exit_code"):
        sys.exit(int(stage_cfg["fail_exit_code"]))

    if action in ("outline", "draft", "revise"):
        if os.environ.get("AUTO_RESEARCH_MODE") != "write":
            raise RuntimeError("write stage executed without AUTO_RESEARCH_MODE=write")
        exp_rel = item["plan"]["experiment"]
        out_md = work_root / exp_rel / "manuscript_sim" / f"{action}_{iid}_{item['version']}.md"
        atomic_write_text(
            out_md,
            f"# Simulated {action.upper()} for {iid}@{item['version']}\n\n"
            f"- Bound headline: `{item['result']['headline']}` = `{item['result']['estimate']} {item['plan']['unit']}`\n"
            f"- Worst slice disclosed: `{item['result']['worst']}`\n",
        )
        return {
            "key": payload["key"],
            "scope": action,
            "idea_id": iid,
            "version": item["version"],
            "artifact": str(out_md.relative_to(work_root)).replace("\\", "/"),
            "full_p_accept_evaluated": False,
        }

    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        raise RuntimeError("explore stage executed without AUTO_RESEARCH_MODE=explore")
    return dict(_build_sim_stage_artifacts_and_receipt(action, item, spec, work_root), key=payload["key"])


def _build_sim_stage_artifacts_and_receipt(action: str, item: dict[str, Any], spec: dict[str, Any], work_root: Path) -> dict[str, Any]:
    """One simulated work request: scope = brief+plan, probe = Gate-0 (+ Tier-1 if it passes), confirm = Tier-2."""
    if action == "scope":
        brief = _sim_field("brief", item, spec, work_root)
        if brief.get("covered") is not False:
            return {"brief": brief}  # the agent stops: no plan for a covered idea
        return {"brief": brief, "plan": _sim_field("plan", item, spec, work_root)}
    if action == "probe":
        probe = _sim_field("probe", item, spec, work_root)
        if not probe.get("duel_passed"):
            return {"probe": dict(probe, cost=float(spec.get("probe_cost", 0.5)))}  # the agent stops: no Tier-1
        return {"probe": probe, "pilot": _sim_field("pilot", item, spec, work_root)}
    if action == "confirm":
        return {"result": _sim_field("result", item, spec, work_root)}
    if action == "checks":
        return _sim_field("checks", item, spec, work_root)
    raise ValueError(f"unknown stage action: {action}")


def _sim_field(action: str, item: dict[str, Any], spec: dict[str, Any], work_root: Path) -> dict[str, Any]:
    iid = item["id"]
    slug = iid.lower().replace("-", "_")
    exp_rel = f"experiments/sim_{slug}"
    exp_dir = work_root / exp_rel
    overrides = spec.get(action, {}).get("receipt_overrides", {})

    if action == "brief":
        covered = bool(spec.get("covered", False))
        verdict = "RED" if covered else "YELLOW"
        exp_dir.mkdir(parents=True, exist_ok=True)
        nov_log = {
            "idea_id": iid,
            "stage": "gateA",
            "date": time.strftime("%Y-%m-%d"),
            "verdict": verdict,
            "openreview_attribution_clean": True,
            "searchers": [
                {"id": "agent_A", "queries": [f"qA_{k}_{iid}" for k in range(5)]},
                {"id": "agent_B", "queries": [f"qB_{k}_{iid}" for k in range(5)]},
            ],
            "hits": [
                {
                    "id": "2612.14443",
                    "title": "DSAL: Continuous-Time Dynamical Action Head",
                    "overlap_level": "high",
                    "cited": True,
                    "delta_boundary": "Covers 1st-order nominal trajectory; leaves contact-switch burst latency unresolved.",
                }
            ],
        }
        atomic_write_json(exp_dir / "novelty_audit_log.json", nov_log)
        base = {
            "loss": f"{iid}: 接触切换 80ms 突发时延下满配控制器恢复失败率 46%",
            "prior": "arXiv:2612.14443 Table 2 & Sec 4.2 (仅覆盖恒定时延一阶轨迹)",
            "gap": "接触法向力跃变窗口内非平稳延迟突发的零特权相位恢复",
            "baseline": "同观测同频率延迟补偿 PID + 3-LR SAC + DSAL 2612.14443",
            "falsifier": "保持平均延迟不变随机打乱突发相位若缺口消失即证伪",
            "covered": covered,
        }
        base.update(overrides)
        return base

    if action == "plan":
        exp_dir.mkdir(parents=True, exist_ok=True)
        statistical = bool(spec.get("statistical", False))
        # Seed initial raw JSON & manifest so preflight(strict=True) genuinely runs on disk!
        raw_p = exp_dir / "results" / "raw_metrics.json"
        est_val = float(spec.get("final_estimate", 8.0))
        base_sr = 52.0
        meth_sr = base_sr + est_val
        atomic_write_json(raw_p, {
            "base_sr_pct": base_sr,
            "method_sr_pct": meth_sr,
            "delta_pp": est_val,
        })
        manifest_data = {
            "idea_id": iid,
            "kl_reduction_mode": "sum",
            "deterministic_seed_invariance_verified": True,
            "headlines": [
                {
                    "name": "primary_net_gain",
                    "benchmark": "Public 3D RoboMimic Can-PH + Square-PH",
                    "unit": "pct",
                    "baseline_sr": base_sr,
                    "method_sr": meth_sr,
                    "json_path": f"{exp_rel}/results/raw_metrics.json",
                    "json_keys": {"baseline": "base_sr_pct", "method": "method_sr_pct"},
                }
            ],
        }
        if spec.get("tamper_manifest_g1"):
            manifest_data["headlines"][0]["method_sr"] = meth_sr + 15.0
        atomic_write_json(exp_dir / "audit_manifest.json", manifest_data)
        if "public_panels" in spec:
            atomic_write_json(exp_dir / "data_public" / "panels.json", spec["public_panels"])
        base = {
            "experiment": exp_rel,
            "axis": "闭环净成功率增益",
            "unit": "pp",
            "target": float(spec.get("target", 7.0)),
            "minimum": float(spec.get("minimum", 5.0)),
            "guard": "非突发标称工况 SR 95% CI 下界 >= -2.0 pp 且单步推理延迟不增",
            "split": "探针集 50 独立物理初态 vs 留出确认集 150 独立物理初态（SHA-256 互斥）",
            "cost_cap": float(spec.get("cost_cap", 6.0)),
            "stop": "Gate-0 缺口 < 15pp 或双净胜 < 5pp 或留出上界 < 5pp 立即止损",
            "statistical": statistical,
        }
        base.update(overrides)
        return base

    if action == "probe":
        probe_fail = bool(spec.get("probe_fail", False))
        oracle_sr = 0.82
        b_srs = {"pid_delay_comp": 0.74, "sac_3lr": 0.72} if probe_fail else {"pid_delay_comp": 0.52, "sac_3lr": 0.49, "dsal_1st": 0.54}
        ours_sr = 0.55 if probe_fail else 0.63
        abl_sr = 0.54 if probe_fail else 0.53
        probe_p = exp_dir / "results" / "stage0_probe.json"
        base = {
            "inputs": {
                "oracle_or_nominal_sr": oracle_sr,
                "baseline_srs": b_srs,
                "probe_seeds": [11, 12],
                "tier1_holdout_seeds": [101, 102, 103],
                "probe_state_ids": [f"{iid}_pstate_11", f"{iid}_pstate_12"],
                "holdout_state_ids": [f"{iid}_hstate_101", f"{iid}_hstate_102", f"{iid}_hstate_103"],
            },
            "ours_sr": ours_sr,
            "ablation_sr": abl_sr,
            "arm_configs": {
                "ours": {"action_dim": 7, "obs_dim": 24, "max_steps": 200, "action_limit": 1.0, "control_hz": 20},
                "dsal_1st": {"action_dim": 7, "obs_dim": 24, "max_steps": 200, "action_limit": 1.0, "control_hz": 20},
            },
            "duel_passed": not probe_fail,
            "source": f"{exp_rel}/results/stage0_probe.json",
        }
        base.update(overrides)
        atomic_write_json(probe_p, base)
        return base

    if action == "pilot":
        pilot_cost = float(spec.get("pilot_cost", 2.0))
        confirm_cap = float(spec.get("confirm_cost_cap", 3.0))
        base = {
            "passed": bool(spec.get("pilot_passed", True)),
            "source": f"{exp_rel}/results/tier1_pilot.json",
            "cost": pilot_cost,
            "confirm_cost_cap": confirm_cap,
        }
        if item.get("plan", {}).get("statistical"):
            if spec.get("fake_g37_bool_only"):
                base["g37"] = {"g37_release_ok": True}
            else:
                p_panel = [0.15 + 0.05 * i for i in range(12)]
                bad_ord = list(reversed(range(12)))
                se = [max(1e-6, math.sqrt(2.0 * p * (1.0 - p) / 20.0)) for p in p_panel]
                g37_res = harness.verify_g37_twin_positive_control(
                    reject_null_fn=lambda px, rl: bool(max(abs(px[i] - rl[i]) / se[i] for i in range(12)) > 3.35),
                    p_true=p_panel,
                    n_real=20,
                    n_proxy=20,
                    n_reps=1200,
                    bad_order=bad_ord,
                    seed=2027,
                )
                base["g37"] = g37_res
        base.update(overrides)
        atomic_write_json(exp_dir / "results" / "tier1_pilot.json", base)
        return base

    if action == "result":
        est_val = float(spec.get("final_estimate", 8.0))
        ci_val = list(spec.get("final_ci", [5.4, 10.6]))
        total_cost = float(spec.get("final_cost", 4.5))
        base = {
            "headline": "primary_net_gain",
            "estimate": est_val,
            "ci": ci_val,
            "cost": total_cost,
            "source": f"{exp_rel}/results/raw_metrics.json#primary_net_gain",
            "worst": str(spec.get("worst", "Square-PH 120ms 极端连发延迟切片净增益缩至 +1.5 pp")),
            "guard_ok": bool(spec.get("guard_ok", True)),
        }
        base.update(overrides)
        atomic_write_json(exp_dir / "results" / "tier2_holdout.json", base)
        return base

    if action == "checks":
        rep_p = exp_dir / "results" / "independent_recheck.md"
        atomic_write_text(rep_p, f"# Independent Verification for {iid}\nAll arms, raw JSON keys, and holdout splits verified.\n")
        base = {
            "independent": True,
            "fair": True,
            "replayed": True,
            "novel": True,
            "holdout": True,
            "objection": str(spec.get("objection", "未覆盖真机柔性夹爪接触顺应性，结论严格限定于刚体 3D 接触基准")),
            "report": f"{exp_rel}/results/independent_recheck.md",
        }
        if "one_test" in spec:
            base["one_test"] = spec["one_test"]
        base.update(overrides)
        return base

    raise ValueError(f"unknown stage action: {action}")


def worker_entry_main(argv: list[str]) -> int:
    ap_w = argparse.ArgumentParser(description="Internal stage worker subprocess")
    ap_w.add_argument("--backend", choices=("sim", "live"), required=True)
    ap_w.add_argument("--sim-spec", type=Path)
    ap_w.add_argument("--live-driver", type=Path)
    ap_w.add_argument("--work-root", type=Path, default=ROOT)
    args = ap_w.parse_args(argv)
    payload = json.load(sys.stdin)

    if args.backend == "sim":
        spec = json.loads(args.sim_spec.read_text(encoding="utf-8")) if args.sim_spec and args.sim_spec.is_file() else {}
        receipt = _execute_sim_stage(payload, spec, args.work_root)
        sys.stdout.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False))
        return 0

    # Live backend: delegate to operator-configured live driver if provided, or run deterministic local preflight/extraction
    if args.live_driver and args.live_driver.is_file():
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(args.live_driver)],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=os.environ.copy(),
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr or proc.stdout)
            return proc.returncode
        sys.stdout.write(proc.stdout)
        return 0

    action = payload["action"]
    item = payload["item"]
    sys.stderr.write(f"PENDING_AGENT_STAGE action={action} id={item.get('id')}: provide stage receipt or --live-driver\n")
    return 75  # EX_TEMPFAIL: keep waiting for active exploration agent without marking permanent crash


# ---------------------------------------------------------------------------
# Batch Orchestrator & Request Consumer (`run-batch`)
# ---------------------------------------------------------------------------
def _read_hub_uuid(queue_dir: Path, role: str) -> str:
    """Same source as research_batch._hub: the queue directory's hub id file. Empty when unconfigured."""
    p = queue_dir / batch.HUB_FILES[role]
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip() if p.is_file() else ""
    except OSError:
        return ""


def _ikey(row: dict[str, Any]) -> str:
    return f"{row['id']}@{row['version']}"


def run_batch_orchestrator(input_jsonl: Path, **kw: Any) -> dict[str, Any]:
    """One orchestrator per state: concurrent callers on the same --state queue up behind this lock."""
    _guard_research_entry()
    state_dir = Path(kw["state_dir"]).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    with queue._state_lock(state_dir / "orchestrator"):
        return _run_batch_orchestrator(input_jsonl, **kw)


def _watch_snapshot(state_dir: Path, qdir: Path, pool: Path | None = None) -> str:
    """What can change between wakes: receipts/checks written by agents, this state's review verdicts and the pool
    file itself (rows someone appends are picked up without re-hanging the watch)."""
    h = hashlib.sha256()
    if pool is not None and pool.is_file():
        st = pool.stat()
        h.update(f"pool|{st.st_size}|{st.st_mtime_ns}\n".encode())
    skip = {"subagent_briefs", "review_outbox", "_sim_queue"}
    for p in sorted(state_dir.rglob("*.json")):
        rel_parts = p.relative_to(state_dir).parts
        if rel_parts[0] in skip or len(rel_parts) != 3:
            continue
        st = p.stat()
        h.update(f"{'/'.join(rel_parts)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    rq = qdir / "review_queue.json"
    if rq.is_file():
        for it in queue._read_reviews(rq)["items"]:
            exp = Path(it.get("exp_dir") or "/nonexistent").resolve()
            if exp.is_relative_to(state_dir):
                h.update(f"{it['idea_id']}|{it['role']}|{it['version']}|{it['status']}|{it.get('verdict')}\n".encode())
    return h.hexdigest()


def _open_work(state_dir: Path) -> dict[str, int]:
    """Requests nobody has claimed yet and review tickets written so far: what the orchestrator must hand out."""
    reqs = sum(1 for _ in claimable_requests(state_dir))
    tickets = len(list((state_dir / "review_outbox").glob("*.json"))) if (state_dir / "review_outbox").is_dir() else 0
    return {"open_requests": reqs, "review_tickets": tickets}


def watch_batch(input_jsonl: Path, *, interval: float = 60.0, timeout: float = 14400.0, **kw: Any) -> dict[str, Any]:
    """Zero-token wait for the orchestrator window: re-runs run-batch with the same arguments only when an agent
    receipt, checks.json or one of this state's review verdicts changed, and returns (waking the model) only when
    there is something to hand out or report: new requests, new review tickets, new cards, new isolations, or
    budget exhaustion / completion. Not a second scheduler: it is the orchestrator's own blocking call."""
    state_dir = Path(kw["state_dir"]).resolve()
    backend = kw.get("backend", "live")
    qd = kw.get("queue_dir")
    qdir = ((Path(qd).resolve() if qd else state_dir) / "_sim_queue") if backend == "sim" else \
        (Path(qd).resolve() if qd else queue.STATE_DIR.resolve())
    _guard_research_entry()
    state_dir.mkdir(parents=True, exist_ok=True)
    with _HostLock(state_dir / "orchestrator.host"):
        return _watch_loop(input_jsonl, qdir, interval, timeout, **kw)


def _watch_loop(input_jsonl: Path, qdir: Path, interval: float, timeout: float, **kw: Any) -> dict[str, Any]:
    state_dir = Path(kw["state_dir"]).resolve()
    deadline = time.monotonic() + timeout
    last_snap = None
    retried = None
    while True:
        snap = _watch_snapshot(state_dir, qdir, input_jsonl) if state_dir.is_dir() else ""
        try:  # a refill back-off that ran out is a change too: re-run so the next refill request goes out
            retry_at = json.loads((state_dir / "batch_ledger.json").read_text(encoding="utf-8")).get("refill_retry_at")
        except (OSError, ValueError, AttributeError):
            retry_at = None
        due = bool(retry_at) and time.time() >= retry_at and retry_at != retried
        if due:
            retried = retry_at
        if snap != last_snap or due:
            last_snap = snap  # what this run consumes; anything landing during the run shows up as a new change
            ledger_p = state_dir / "batch_ledger.json"
            before = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else {}
            before_open = _open_work(state_dir) if state_dir.is_dir() else {"open_requests": 0, "review_tickets": 0}
            res = run_batch_orchestrator(input_jsonl, **kw)
            after_open = _open_work(state_dir)
            led = res["ledger"]
            events = {
                "new_cards": [k for k in led["completed"] if k not in before.get("completed", [])],
                "new_errors": [e for e in led["isolated_errors"] if e not in before.get("isolated_errors", [])],
                "open_requests": after_open["open_requests"],
                "new_review_tickets": after_open["review_tickets"] - before_open["review_tickets"],
                "status": res["status"],
            }
            if (events["new_cards"] or events["new_errors"] or events["open_requests"]
                    or events["new_review_tickets"] > 0 or res["status"] in ("COMPLETED", "BUDGET_EXHAUSTED")):
                return dict(events, wake=True, summary_path=res.get("summary_path"))
            continue  # re-check at once: our own writes or a receipt that arrived mid-run
        if time.monotonic() >= deadline:
            return {"wake": False, "status": "TIMEOUT"}
        time.sleep(interval)


def _run_batch_orchestrator(
    input_jsonl: Path,
    *,
    state_dir: Path,
    queue_dir: Path | None = None,
    work_root: Path | None = None,
    max_active: int = 6,
    batch_budget_gpuh: float = math.inf,
    backend: str = "live",
    sim_spec_path: Path | None = None,
    live_driver: Path | None = None,
    retire: tuple[str, str] | None = None,
    stop_after_ticks: int = 0,
    max_ticks: int = 80,
    refill_below: int = 0,
    peer_pools: tuple[str, ...] = (),
    direction: str = "",
) -> dict[str, Any]:
    """Progress is tracked per ID@version. Only this state's own review tickets are touched.
    batch_budget_gpuh: inf (the default) means no batch cap. refill_below > 0 keeps the batch going: when fewer
    candidates than that are left unstarted, a 0-GPU `refill` request asks an agent for new ones (see REFILL_BRIEF)."""
    if batch_budget_gpuh != math.inf and not (math.isfinite(batch_budget_gpuh) and batch_budget_gpuh >= 0):
        raise ValueError("batch_budget_gpuh must be a non-negative number, or inf for no cap")
    unlimited = batch_budget_gpuh == math.inf
    wroot = (work_root or ROOT).resolve()
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    if backend == "sim":
        # The simulator answers reviews itself: it always gets its own sub-queue, never a shared one.
        qdir = (queue_dir.resolve() if queue_dir else state_dir) / "_sim_queue"
    else:
        qdir = queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve()
    qdir.mkdir(parents=True, exist_ok=True)
    if backend == "sim":
        for role in ("auditor", "controller"):
            hub_p = qdir / batch.HUB_FILES[role]
            if not hub_p.is_file():
                hub_p.write_text(f"SIM-{role.upper()}-HUB\n", encoding="utf-8")

    ledger_path = state_dir / "batch_ledger.json"
    bledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
    if _ingest_refills(state_dir, input_jsonl, bledger, peer_pools, wroot):
        atomic_write_json(ledger_path, bledger)

    raw_rows: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    for line_no, ln in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            raw_rows.append(obj)
        except Exception as exc:
            parse_errors.append({"line": line_no, "error": str(exc)})

    if retire and (len(raw_rows) != 1 or parse_errors):
        raise ValueError("--retire requires exactly one valid item")

    pool, dropped = deduplicate_candidates(raw_rows, repo_root=wroot)
    sim_spec = json.loads(sim_spec_path.read_text(encoding="utf-8")) if (sim_spec_path and sim_spec_path.is_file()) else {}

    for k, v in (("active", []), ("completed", []), ("isolated_errors", []), ("dispatch_counts", {}),
                 ("paid_dispatches", {}), ("stage_entered", {}), ("stage_completed", {}), ("recovered_from_disk", 0),
                 ("stale_reviews_blocked", 0), ("unauthorized_writes", 0), ("duplicate_paid_dispatches", 0),
                 ("late_review_tests_fired", []), ("request_keys", [])):
        bledger.setdefault(k, v)

    row_by_key = {_ikey(r): r for r in pool}
    # Items still active from an earlier call keep going even if this input no longer lists them.
    for k in bledger["active"]:
        if k not in row_by_key and "@" in k:
            iid, ver = k.split("@", 1)
            row_by_key[k] = {"id": iid, "version": ver}
    failed = {e["key"] for e in bledger["isolated_errors"] if "key" in e}
    remaining = [k for k in (_ikey(r) for r in pool)
                 if k not in bledger["completed"] and k not in failed and k not in bledger["active"]]

    child_env_base = os.environ.copy()
    child_env_base["AUTO_RESEARCH_QUEUE_DIR"] = str(qdir)
    closed = lambda iid, data, stage: False  # noqa: E731
    cfg = SimpleNamespace(mode="explore", state=state_dir, authorize=[], worker=None, scope=None, timeout=300, gate=closed,
                          require_paper=backend == "live")
    spawn_worker = backend == "sim" or bool(live_driver)
    budget_blocked: list[str] = []
    ticks = 0

    def fdir_of(k: str) -> Path:
        if k not in row_by_key:  # a finished version from an earlier input
            iid, ver = k.split("@", 1)
            row_by_key[k] = {"id": iid, "version": ver}
        r = row_by_key[k]
        return state_dir / r["id"] / r["version"]

    def work_of(k: str) -> dict[str, Any]:
        wp = fdir_of(k) / "work.json"
        return json.loads(wp.read_text(encoding="utf-8")) if wp.is_file() else {"id": row_by_key[k]["id"]}

    def isolate(k: str, error: str, **extra: Any) -> None:
        if k in bledger["active"]:
            bledger["active"].remove(k)
        bledger["isolated_errors"].append(dict(key=k, id=row_by_key[k]["id"], version=row_by_key[k]["version"],
                                               error=error, **extra))

    def committed(k: str, ev: dict[str, Any] | None) -> float:
        """Spent plus reserved GPUh: an open probe reserves the plan cap, an open confirm its confirm cap.
        Costs are cumulative, so the latest stage's cost counts alone. A failed probe ends the idea and counts
        its own cost; without a valid one (older receipts) it keeps the plan reservation."""
        w = work_of(k)
        spent = batch.valid_gpuh
        res, pilot, plan = w.get("result") or {}, w.get("pilot") or {}, w.get("plan") or {}
        probe = w.get("probe") or {}
        cap = float(plan["cost_cap"]) if batch.number(plan.get("cost_cap")) else 0.0
        if probe.get("duel_passed") is False:
            return float(probe["cost"]) if spent(probe.get("cost")) else cap
        if spent(res.get("cost")):
            return float(res["cost"])
        act = (ev or {}).get("action")
        if spent(pilot.get("cost")):
            extra = pilot.get("confirm_cost_cap") if act == "WAIT_CONFIRM" else 0
            return float(pilot["cost"]) + (float(extra) if spent(extra) else 0.0)
        return cap if act == "WAIT_PROBE" or probe else 0.0

    with _patch_attr(batch, "ROOT", wroot), _patch_attr(ap, "ROOT", wroot), \
            _patch_attr(queue, "STATE_DIR", qdir), \
            _patch_attr(queue, "REVIEW_QUEUE_FILE", qdir / "review_queue.json"), \
            _patch_attr(queue, "NV_LANES_FILE", qdir / "nv_lanes.json"):

        def route_one(k: str) -> dict[str, Any] | None:
            row = row_by_key[k]
            explore_in = {f: row[f] for f in ("id", "version", "topic", "paper", "brief", "plan") if f in row}
            try:
                try:
                    ev = batch.route(explore_in, cfg)
                except ValueError as exc:
                    if "use a new version" not in str(exc) or not (fdir_of(k) / "work.json").is_file():
                        raise
                    # The input changed under a running item: ignore the change, keep in-flight work and its slot.
                    note = {"key": k, "error": str(exc)}
                    if note not in bledger.setdefault("input_conflicts", []):
                        bledger["input_conflicts"].append(note)
                    ev = batch.route({"id": row["id"], "version": row["version"]}, cfg)
            except Exception as exc:
                isolate(k, str(exc))
                return None
            act = ev.get("action", "")
            if act.startswith("WAIT_") and ev.get("key") and ev["key"] not in bledger["request_keys"]:
                bledger["request_keys"].append(ev["key"])
                stage = act[5:].lower()
                bledger["stage_entered"][stage] = bledger["stage_entered"].get(stage, 0) + 1
            if "decision" in ev:
                atomic_write_text(fdir_of(k) / "RESULT_CARD.md", render_result_card_md(ev, work_of(k)))
                bledger["active"].remove(k)
                if k not in bledger["completed"]:
                    bledger["completed"].append(k)
                if retire:
                    rc_ret = subprocess.run(
                        [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "offline_queue" / "wait_job_done.py"),
                         "--retire-lane", retire[0], "--cid", retire[1]],
                        env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                        capture_output=True, text=True, encoding="utf-8",
                    ).returncode
                    if rc_ret != 0:
                        raise RuntimeError(f"retire lane failed rc={rc_ret}")
                return None
            return ev

        events: dict[str, dict[str, Any]] = {}
        while ticks < max_ticks:
            ticks += 1
            before_state = json.dumps(bledger, sort_keys=True)

            # 0) Promote receipts a crashed worker already staged on disk (no re-dispatch).
            for k in list(bledger["active"]):
                fdir = fdir_of(k)
                for stage in batch.STAGES:
                    rec_p, staged_p = fdir / f"{stage}.json", fdir / f"{stage}.staged_receipt.json"
                    if staged_p.is_file() and not rec_p.is_file():
                        try:
                            cinfo = json.loads((fdir / f"{stage}.claim.json").read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            cinfo = {}
                        if cinfo.get("attempt"):  # a host attempt: only its wrapper + promotion may settle it
                            staged_p.replace(staged_p.with_name(staged_p.name + f".ignored-{int(time.time())}"))
                            continue
                        with queue._state_lock(fdir / f"{stage}.claim"):
                            atomic_write_json(rec_p, json.loads(staged_p.read_text(encoding="utf-8")))
                            staged_p.unlink(missing_ok=True)
                            atomic_write_json(fdir / f"{stage}.claim.json", {"stage": stage, "status": "RECOVERED_FROM_DISK"})
                        bledger["recovered_from_disk"] += 1
                        bledger["stage_completed"][stage] = bledger["stage_completed"].get(stage, 0) + 1

            # 1) Route everything with paid stages closed.
            cfg.gate = closed
            events = {}
            for k in list(bledger["active"]):
                ev = route_one(k)
                if ev is not None:
                    events[k] = ev

            # 2) One GPU pool and one budget for both paid stages: finish confirmations first,
            #    then open probes for the best-evidenced ideas. Budget counts spent + reserved.
            gpu_busy = sum(ev.get("action") in ("WAIT_PROBE", "WAIT_CONFIRM") for ev in events.values())
            spent_keys = set(bledger["active"]) | set(bledger["completed"]) | {e["key"] for e in bledger["isolated_errors"] if "key" in e}
            used = sum(committed(k, events.get(k)) for k in spent_keys)
            confirm_ready = sorted(k for k, ev in events.items() if ev.get("action") == "READY_FOR_CONFIRM")
            probe_ready = sorted((k for k, ev in events.items() if ev.get("action") == "READY_FOR_PROBE"),
                                 key=lambda k: batch.rank_key(work_of(k)))
            allowed: set[tuple[str, str]] = set()
            budget_blocked = []
            for k, stage in [(k, "confirm") for k in confirm_ready] + [(k, "probe") for k in probe_ready]:
                w = work_of(k)
                need = (w.get("pilot") or {}).get("confirm_cost_cap") if stage == "confirm" else (w.get("plan") or {}).get("cost_cap")
                need = float(need) if batch.number(need) else math.inf
                if gpu_busy >= max_active:
                    break
                if not unlimited and used + need > batch_budget_gpuh + 1e-9:
                    budget_blocked.append(k)
                    continue
                allowed.add((row_by_key[k]["id"], stage))
                gpu_busy += 1
                used += need
            if allowed:
                cfg.gate = lambda iid, data, stage: (iid, stage) in allowed  # noqa: E731
                for k in [k for k in events if (row_by_key[k]["id"], "confirm") in allowed or (row_by_key[k]["id"], "probe") in allowed]:
                    ev = route_one(k)
                    if ev is None:
                        events.pop(k, None)
                    else:
                        events[k] = ev
                cfg.gate = closed

            # 3) Admit new ideas into the 0-GPU scope buffer (twice the GPU slots) while budget remains.
            desk = sum(ev.get("action") in ("WAIT_SCOPE", "READY_FOR_PROBE") for ev in events.values())
            busy_ids = {row_by_key[a]["id"] for a in bledger["active"]}
            deferred: list[str] = []
            while remaining and desk < 2 * max_active and (
                    unlimited or used < batch_budget_gpuh or (batch_budget_gpuh == 0 and used == 0)):
                k = remaining.pop(0)
                if row_by_key[k]["id"] in busy_ids:  # an older version of this ID is still running: wait for it
                    deferred.append(k)
                    continue
                busy_ids.add(row_by_key[k]["id"])
                bledger["active"].append(k)
                ev = route_one(k)
                if ev is not None:
                    events[k] = ev
                desk += 1
            remaining[:0] = deferred

            # 4) Execute requests only with a real backend (sim or operator driver). Live agents read requests directly.
            for k in list(bledger["active"]) if spawn_worker else []:
                fdir = fdir_of(k)
                for stage in batch.STAGES:
                    req_p, rec_p = fdir / f"{stage}.request.json", fdir / f"{stage}.json"
                    if not req_p.is_file() or rec_p.is_file():
                        continue
                    req_obj = json.loads(req_p.read_text(encoding="utf-8"))
                    key = req_obj["key"]
                    claim_p, staged_p = fdir / f"{stage}.claim.json", fdir / f"{stage}.staged_receipt.json"
                    with queue._state_lock(fdir / f"{stage}.claim"):
                        if rec_p.is_file():
                            continue
                        if claim_p.is_file():
                            info = json.loads(claim_p.read_text(encoding="utf-8"))
                            isolate(k, f"EXECUTOR_FAILED_NO_RECEIPT (exit={info.get('exit_code', '?')}); blocked duplicate dispatch",
                                    stage=stage, request=key)
                            break
                        if stage in batch.PAID:
                            prev = bledger["paid_dispatches"].get(key, 0)
                            bledger["duplicate_paid_dispatches"] += prev >= 1
                            bledger["paid_dispatches"][key] = prev + 1
                        bledger["dispatch_counts"][key] = bledger["dispatch_counts"].get(key, 0) + 1
                        atomic_write_json(claim_p, {"key": key, "stage": stage, "status": "RUNNING", "claimed_by_pid": os.getpid()})
                    worker_cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                                  "_worker", "--backend", backend, "--work-root", str(wroot)]
                    if sim_spec_path:
                        worker_cmd += ["--sim-spec", str(sim_spec_path)]
                    if live_driver:
                        worker_cmd += ["--live-driver", str(live_driver)]
                    proc = subprocess.run(
                        worker_cmd, input=json.dumps(dict(req_obj, staged_receipt_path=str(staged_p)), ensure_ascii=False),
                        capture_output=True, text=True, encoding="utf-8",
                        env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                    )
                    answer = None
                    if proc.returncode == 0:
                        try:
                            answer = json.loads(proc.stdout)
                        except ValueError:
                            answer = None
                    if isinstance(answer, dict) and answer.get("key", key) == key:
                        atomic_write_json(rec_p, dict(answer, key=key))
                        atomic_write_json(claim_p, {"key": key, "stage": stage, "status": "DONE", "exit_code": 0})
                        bledger["stage_completed"][stage] = bledger["stage_completed"].get(stage, 0) + 1
                    elif proc.returncode == 75:
                        claim_p.unlink(missing_ok=True)  # driver not ready; request stays for the agent
                    else:
                        why = "answered another request" if isinstance(answer, dict) else (proc.stderr or "")[:400]
                        atomic_write_json(claim_p, {"key": key, "stage": stage, "status": "FAILED",
                                                    "exit_code": proc.returncode, "stderr": why})
                        if proc.returncode == 99 and stop_after_ticks:
                            atomic_write_json(ledger_path, bledger)
                            return {"status": "SIMULATED_PROCESS_CRASH", "ticks": ticks, "ledger": bledger}

            # 5) Review tickets: only this state's current ones (id, role, evidence version, packet path).
            own = {}
            for k, ev in events.items():
                if ev.get("action") in ("WAIT_AUDITOR", "WAIT_CONTROLLER"):
                    role = ev["action"][5:].lower()
                    own[(row_by_key[k]["id"], role, ev["evidence_version"])] = k
            rq_file = qdir / "review_queue.json"
            if own and rq_file.is_file():
                outbox_dir = state_dir / "review_outbox"
                for item_q in queue._read_reviews(rq_file)["items"]:
                    tag = (item_q["idea_id"], item_q["role"], item_q["version"])
                    k = own.get(tag)
                    if item_q["status"] != "PENDING" or k is None or Path(item_q.get("exp_dir", "")).resolve() != fdir_of(k).resolve():
                        continue
                    iid_q, role_q, ver_q = tag
                    out_ticket = outbox_dir / f"{role_q}_{iid_q}_{ver_q[:16]}.json"
                    if not out_ticket.is_file():
                        atomic_write_json(out_ticket, {
                            "idea_id": iid_q, "role": role_q, "evidence_version": ver_q,
                            "target_hub_cid": _read_hub_uuid(qdir, role_q) or "UNREGISTERED_HUB",
                            "evidence_path": str(Path(item_q["exp_dir"]) / item_q.get("note", "evidence.json")),
                            "deliver": ("PASS 前把 checks.json（含 evidence_version 与 reviewer）写入同目录"
                                        if role_q == "controller" else "只审原始证据，给 PASS/HOLD/STOP"),
                        })
                        bledger["stage_entered"][role_q] = bledger["stage_entered"].get(role_q, 0) + 1
                    if backend != "sim":
                        continue
                    idea_spec = sim_spec.get("ideas", {}).get(iid_q, {})
                    stale_ver = idea_spec.get("inject_stale_pass_version")
                    stale_tag = f"{iid_q}:{role_q}:{stale_ver}"
                    if stale_ver and stale_tag not in bledger["late_review_tests_fired"]:
                        bledger["late_review_tests_fired"].append(stale_tag)
                        with redirect_stdout(io.StringIO()):
                            rc = queue.manage_review_queue("resolve", iid_q, role_q, version=str(stale_ver),
                                                           verdict="PASS", note="late_old_version_reply")
                        bledger["stale_reviews_blocked"] += rc == 3
                    verdict_val = str(idea_spec.get("review_verdicts", {}).get(role_q, "PASS"))
                    if verdict_val == "WAIT":
                        continue
                    if role_q == "controller" and verdict_val == "PASS":
                        checks = _build_sim_stage_artifacts_and_receipt("checks", work_of(k), idea_spec, wroot)
                        atomic_write_json(fdir_of(k) / "checks.json", dict(checks, evidence_version=ver_q,
                                                                          reviewer=_read_hub_uuid(qdir, "controller")))
                    with redirect_stdout(io.StringIO()):
                        rc = queue.manage_review_queue("resolve", iid_q, role_q, version=ver_q,
                                                       verdict=verdict_val, note=f"verified_{role_q}_{ver_q[:12]}")
                    if rc == 0:
                        bledger["stage_completed"][role_q] = bledger["stage_completed"].get(role_q, 0) + 1

            atomic_write_json(ledger_path, bledger)
            if stop_after_ticks and ticks >= stop_after_ticks:
                break
            if not bledger["active"] and not remaining:
                break
            if json.dumps(bledger, sort_keys=True) == before_state and not any(
                    (fdir_of(k) / f"{s_}.json").is_file() and events.get(k, {}).get("action") == "WAIT_" + s_.upper()
                    for k in bledger["active"] for s_ in batch.STAGES):
                break

    # Build final 1-screen summary
    cards: list[dict[str, Any]] = []
    for k in bledger["completed"]:
        if k in row_by_key and (fdir_of(k) / "card.json").is_file():
            cards.append(json.loads((fdir_of(k) / "card.json").read_text(encoding="utf-8")))
    waiting_list = [dict(id=row_by_key[k]["id"], version=row_by_key[k]["version"],
                         action=events.get(k, {}).get("action", "?"), budget_blocked=k in budget_blocked)
                    for k in bledger["active"] if k in row_by_key]
    not_started = [dict(id=row_by_key[k]["id"], version=row_by_key[k]["version"],
                        action="QUEUED" if unlimited else "NOT_STARTED_BUDGET") for k in remaining]
    if waiting_list or not_started:
        status = "BUDGET_EXHAUSTED" if not unlimited and (not_started or any(w["budget_blocked"] for w in waiting_list)) \
            and not any(w["action"].startswith("WAIT_") for w in waiting_list) else "PARTIAL_WAITING"
    else:
        status = "COMPLETED"
    # Refill keeps an uncapped batch going; a capped one that ran out of budget asks for nothing new.
    refill_wait = None if status == "BUDGET_EXHAUSTED" else _refill_tick(
        state_dir, input_jsonl, bledger, len(remaining), refill_below, peer_pools, {row_by_key[k]["id"] for k in row_by_key},
        direction)
    if refill_wait:
        waiting_list.append(refill_wait)
        status = "PARTIAL_WAITING"
        atomic_write_json(ledger_path, bledger)
    summary_md = render_batch_summary_md(
        cards,
        waiting_items=waiting_list + not_started,
        isolated_errors=bledger["isolated_errors"],
        dropped=dropped,
        metrics=bledger,
    )
    atomic_write_text(state_dir / "BATCH_SUMMARY.md", summary_md)
    return {
        "status": status,
        "ticks": ticks,
        "cards": cards,
        "dropped": dropped,
        "waiting": waiting_list + not_started,
        "isolated_errors": bledger["isolated_errors"],
        "ledger": bledger,
        "summary_path": str(state_dir / "BATCH_SUMMARY.md"),
    }


def write_selected_candidates(
    *,
    state_dir: Path,
    idea_specs: list[str],
    scope: str,
    default_version: str = "",
    work_root: Path | None = None,
    queue_dir: Path | None = None,
    backend: str = "live",
    sim_spec_path: Path | None = None,
    live_driver: Path | None = None,
) -> dict[str, Any]:
    """Bind user-named candidate IDs to frozen WRITE_CANDIDATE tokens automatically and execute ONLY those."""
    if scope not in ("outline", "draft", "revise"):
        raise ValueError("scope must be outline, draft, or revise")
    if os.environ.get("AUTO_RESEARCH_MODE") in ("survey", "review", "explore"):
        raise ValueError("write-selected is a user authorization; it cannot run inside a research task")
    if not idea_specs:
        raise ValueError("must explicitly specify at least one idea ID")

    wroot = (work_root or ROOT).resolve()
    state_dir = state_dir.resolve()
    qdir = queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve()
    child_env = os.environ.copy()
    child_env["AUTO_RESEARCH_QUEUE_DIR"] = str(qdir)

    selected_rows: list[dict[str, str]] = []
    tokens: list[str] = []
    grant_records: list[dict[str, Any]] = []

    with _patch_attr(batch, "ROOT", wroot), _patch_attr(ap, "ROOT", wroot):
        for spec_raw in idea_specs:
            part = spec_raw.strip()
            if not part:
                continue
            if ":" in part:
                iid, ver = part.split(":", 1)
                iid, ver = iid.strip().upper(), ver.strip()
            elif "@" in part and len(part.split("@", 1)[1]) < 32:
                iid, ver = part.split("@", 1)
                iid, ver = iid.strip().upper(), ver.strip()
            else:
                iid, ver = part.upper(), default_version.strip()

            idea_dir = state_dir / iid
            if not idea_dir.is_dir():
                raise ValueError(f"{iid}: not found in state directory")

            if not ver:
                cand_vers = []
                for vdir in sorted(idea_dir.iterdir()):
                    cp = vdir / "card.json"
                    if vdir.is_dir() and cp.is_file():
                        cobj = json.loads(cp.read_text(encoding="utf-8"))
                        if cobj.get("decision") == "WRITE_CANDIDATE":
                            cand_vers.append(vdir.name)
                if len(cand_vers) == 0:
                    raise ValueError(f"{iid}: no frozen WRITE_CANDIDATE version available")
                if len(cand_vers) > 1:
                    raise ValueError(f"{iid}: multiple WRITE_CANDIDATE versions {cand_vers}; specify {iid}:<version>")
                ver = cand_vers[0]

            vdir = idea_dir / ver
            work_p = vdir / "work.json"
            card_p = vdir / "card.json"
            if not work_p.is_file() or not card_p.is_file():
                raise ValueError(f"{iid}@{ver}: missing frozen work.json or card.json")
            work_data = json.loads(work_p.read_text(encoding="utf-8"))
            card_data = json.loads(card_p.read_text(encoding="utf-8"))
            computed_token = f"{iid}@{batch.digest(work_data)}"
            if card_data.get("decision") != "WRITE_CANDIDATE" or card_data.get("token") != computed_token:
                raise ValueError(f"{iid}@{ver}: card is not a valid unmodified WRITE_CANDIDATE")
            if batch.card(work_data).get("decision") != "WRITE_CANDIDATE":
                raise ValueError(f"{iid}@{ver}: recomputed card decision changed")
            # Re-verify underlying raw results & manifest on disk before issuing write grant!
            batch.preflight(work_data, final=True)
            exp_rel = work_data["plan"]["experiment"]
            manifest_bytes = (wroot / exp_rel / "audit_manifest.json").read_bytes()

            tokens.append(computed_token)
            selected_rows.append({"id": iid, "version": ver})
            grant_records.append({
                "id": iid,
                "version": ver,
                "scope": scope,
                "token": computed_token,
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "granted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })

        grants_file = state_dir / "write_grants.jsonl"
        with open(grants_file, "a", encoding="utf-8", newline="\n") as gf:
            for gr in grant_records:
                gf.write(json.dumps(gr, ensure_ascii=False) + "\n")

        # Step 1: Route through research_batch.route in write mode to emit `<scope>.request.json` ONLY for authorized rows
        w_cfg = SimpleNamespace(
            mode="write",
            state=state_dir,
            authorize=tokens,
            worker=None,
            scope=scope,
            timeout=300,
        )
        delivered: list[dict[str, Any]] = []
        for srow in selected_rows:
            ev = batch.route(srow, w_cfg)
            if ev.get("action") == "ALREADY_DELIVERED":
                delivered.append(ev)
                continue
            vdir = state_dir / srow["id"] / srow["version"]
            req_p = vdir / f"{scope}.request.json"
            rec_p = vdir / f"{scope}.json"
            req_obj = json.loads(req_p.read_text(encoding="utf-8"))
            if backend == "live" and not live_driver:
                delivered.append({"id": srow["id"], "version": srow["version"], "action": "WAIT_" + scope.upper(),
                                  "request": str(req_p)})
                continue

            worker_cmd = [
                sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                "_worker", "--backend", backend, "--work-root", str(wroot),
            ]
            if sim_spec_path:
                worker_cmd += ["--sim-spec", str(sim_spec_path)]
            if live_driver:
                worker_cmd += ["--live-driver", str(live_driver)]
            proc = subprocess.run(
                worker_cmd,
                input=json.dumps(req_obj, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**child_env, "AUTO_RESEARCH_MODE": "write"},
            )
            if proc.returncode != 0:
                raise RuntimeError(f"write worker failed for {srow['id']} rc={proc.returncode}: {proc.stderr}")
            receipt_obj = json.loads(proc.stdout)
            if receipt_obj.get("key", req_obj["key"]) != req_obj["key"]:
                raise RuntimeError(f"write worker for {srow['id']} answered another request")
            receipt_obj = dict(receipt_obj, key=req_obj["key"])
            atomic_write_json(rec_p, receipt_obj)
            delivered.append({"id": srow["id"], "version": srow["version"], "action": "DELIVERED", "scope": scope, "receipt": receipt_obj})

    return {"grants": grant_records, "delivered": delivered}


_BRIEF_HEAD = (
    "# {iid}@{ver} · {stage}\n"
    "- 请求：`{req}`（item 是已冻结的输入；hints 是最相近的已淘汰课题及死因，先看）\n"
    "- 交付：UTF-8 无 BOM 原子写 `{rec}`，必须带 `\"key\": \"{key}\"`；写完即退出\n"
    "- 途中发现本题范围外、尚未解决且有证据的新问题，可在回执加 `leads`（最多 3 条，每条 topic/evidence/why_unsolved），"
    "由编排窗去重后另立新题；不要为此偏离本题\n"
)
STAGE_BRIEF = {
    "scope": _BRIEF_HEAD + (
        "- 只做 0-GPU 立项：`ledger_cli.py lessons --query`、双路查重（`batch_novelty_fetch.py`{runtime_scope_hint}）、找最强近邻与平凡基线\n"
        "- item 有 paper_required 或 paper 时，按 docs/AGENT_CONTRACT.md 独立核查论文主张，重查近邻原文、损失分母及部署条件。"
        "在 brief.paper_review 写最强拒稿理由、能区分解释的同预算对照、预言无增益的负对照及留出检验。缺证交 hold，不补造数据。"
        "仅换任务、表征诊断无法改变决策、简单方法能解释收益均不足以立项。只为本题负责，不要求同批共享问题。\n"
        "- 回执 `brief`（loss/prior/gap/baseline/falsifier/covered，可加 crowding=近 12 个月直接近邻数，未查写 null）"
        "与 `plan`（experiment=experiments/<dir>、axis、unit、target、minimum、guard、split、cost_cap、stop，统计题加 statistical）\n"
        "- 近邻已覆盖就只交 brief（covered=true），不写 plan。不加载写作指南\n"),
    "probe": _BRIEF_HEAD + (
        "- 先跑 Stage-0a（Oracle + 2 个对口强基线，`tier1_harness.evaluate_gate0_probe`），再同 seed 跑 Ours+1 消融\n"
        "- 上卡默认用 `run_remote_experiment.py --stage probe --node auto`（首次探针尚无结果清单；选卡顺序见 docs/COLAB_REMOTE.md §2.1，也可显式 `--node`；`l40s-1` 有排队时不要硬写 `--node l40s-1` 干等），守 G12 同实验全臂同卡。普通训练加 `--share-ok` 允许执行端合卡，测时/FPS 类不加\n"
        "- 守 Stage-0 `<=0.75 GPUh`：探针不过立即只交 `probe`（`duel_passed: false`，含 `cost`：已花 GPUh）腾出槽位，不要单题占槽反复跑 2 轮以上探针；过了再跑 Tier-1，交 `probe` 与 `pilot`（passed/source/cost/confirm_cost_cap，统计题附 g37 完整回执）\n"),
    "confirm": _BRIEF_HEAD + (
        "- 只在留出集跑确认实验（Tier-2），用 `run_remote_experiment.py --node auto`（或显式 `--node boden-4090d|colab-g1|l40s-1|colab`，守 G12 同卡；普通训练可加 `--share-ok`），交 `result`（headline/estimate/ci/source/worst/guard_ok/cost）\n"
        "- headline 必须与 audit_manifest.json 同名主项一致\n"),
}
WRITE_BRIEF = _BRIEF_HEAD + (
    "- 写作范围 `{stage}` 已获用户授权。先读 docs/PAPER_WRITING_AND_SEALING_GUIDE.md，只做所托范围\n")
STAGE_BRIEF["refill"] = (
    "# 补题 {ver}\n"
    "- 请求：`{req}`。pool 是本线候选池，want 是建议补几道，pool_ids 是池里已有题号，peer_pools 是其他线的候选池（只读）\n"
    "- 交付：UTF-8 无 BOM 原子写 `{rec}`，带 `\"key\": \"{key}\"`，`candidates` 是列表，每项 "
    "按 docs/AGENT_CONTRACT.md 交 id、version、topic，新请求 paper_policy=1 必交 paper。"
    "同批可并行提出多个独立科学问题，不限一个假说，不为凑数拆成任务。先去掉环境名写清可证伪的论文主张，换场景并入验证。"
    "从已录用论文借鉴具体论证，再找最强近邻和未解决的实际损失。优先证据扎实、差异明确、可复现的小贡献。"
    "列出平凡解释、同预算强基线、区分性预测、停止条件和留出检验。查不到就少交或交空列表。"
    "不交 brief（立项阶段独立写）。不要自己改池子文件，管线会去重后追加；写完即退出\n"
    "- 先看新线索：`python -X utf8 scripts/research_consumer.py leads --state <请求里的 state>`。值得做的写成候选；"
    "每条都用 `lead-done` 记 `pooled:<新题号>` 或 `dropped:<理由>`；请求里 direction 非空时，方向外的线索不记，留给编排窗转交\n"
    "- 方向：请求里 direction 非空就只在这个方向内找；为空则不设限。遵守 AGENTS.md 选题口径。"
    "用经验挑题、排序，不用来卡题：先读 `ledger_cli.py lessons`、"
    "docs/ELIMINATED_IDEAS_DIGEST.md、docs/FALSIFICATION_LESSONS.md。墓碑多死于加模块打不过调好的原版、3–15 行平凡基线打平、"
    "基准没有余量；优先选缺口能在公开 3D 基准上直接量出、两条同预算强基线明确、最便宜的反证实验最快出结果的问题\n"
    "- 去重：pool_ids、peer_pools、`ledger_cli.py status --active` 和墓碑；同一问题换名不算新题。题号沿用本池已有题号的前缀与编号规则，"
    "不与台账或任何池重复（管线也会按题号和去术语后的问题指纹去重，重复的不计入）。只做文献和代码调研，不开 GPU\n"
)


def claimable_requests(state_dir: Path):
    """The single definition of 'work an agent may take now'. Pure read: next-actions claims, watch only counts."""
    state_dir = state_dir.resolve()
    if not state_dir.is_dir():
        return
    ledger_p = state_dir / "batch_ledger.json"
    isolated = {e.get("key") for e in json.loads(ledger_p.read_text(encoding="utf-8")).get("isolated_errors", [])} \
        if ledger_p.is_file() else set()
    granted: set[tuple[str, str, str]] = set()
    grants_p = state_dir / "write_grants.jsonl"
    if grants_p.is_file():
        for line in grants_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                card_p = state_dir / g["id"] / g["version"] / "card.json"
                if card_p.is_file() and json.loads(card_p.read_text(encoding="utf-8")).get("token") == g.get("token"):
                    granted.add((g["id"], g["version"], g["scope"]))
    for idir in sorted(state_dir.iterdir()):
        if not idir.is_dir() or idir.name in ("review_outbox", "subagent_briefs", "_sim_queue"):
            continue
        for vdir in sorted(idir.iterdir()):
            if not vdir.is_dir() or f"{idir.name}@{vdir.name}" in isolated:
                continue
            # Research stages run until the card; writing stages only exist with a recorded user grant.
            stages = ["refill"] if idir.name == REFILL_DIR else \
                [st for st in ("outline", "draft", "revise") if (idir.name, vdir.name, st) in granted] \
                if (vdir / "card.json").is_file() else list(batch.STAGES)
            for stage in stages:
                req_p, rec_p, claim_p = (vdir / f"{stage}.request.json", vdir / f"{stage}.json", vdir / f"{stage}.claim.json")
                if req_p.is_file() and not rec_p.is_file() and not claim_p.is_file():
                    yield idir, vdir, stage, req_p, rec_p, claim_p


def _guard_research_entry() -> None:
    if os.environ.get("AUTO_RESEARCH_MODE") in ("survey", "review", "write"):
        raise ValueError("run-batch / watch / next-actions belong to an exploration task; this task is read-only or writing")


# ---------------------------------------------------------------------------
# Antigravity Runtime Adapter (tier aliases, subagent payload & brief hints)
# ---------------------------------------------------------------------------
_ANTIGRAVITY_SUBAGENT_MODEL_ALIASES: dict[str, str] = {
    "inherit": "inherit",
    "pro": "pro",
    "neon": "pro",
    "gemini-neon": "pro",
}
_ANTIGRAVITY_SCOPE_HINT = "，派 >=2 路 `research` 子代理保持 `Model=\"inherit\"` 禁降级"


def _resolve_antigravity_subagent_model(model: str) -> str:
    """Normalize friendly tier names to Antigravity invoke_subagent enums; reject unknown or downgraded tiers."""
    key = (model or "").strip().lower()
    if key in _ANTIGRAVITY_SUBAGENT_MODEL_ALIASES:
        return _ANTIGRAVITY_SUBAGENT_MODEL_ALIASES[key]
    raise ValueError(
        f"unsupported or downgraded subagent_model {model!r}; allowed values are "
        "'inherit' or 'pro' (Neon; aliases: neon, gemini-neon)"
    )


def _build_antigravity_subagent_action(idea_id: str, stage: str, exec_model: str) -> dict[str, str]:
    """Build Antigravity invoke_subagent payload. Only probe/confirm use exec_model; scope and writing stay inherit."""
    stage_model = exec_model if stage in ("probe", "confirm") else "inherit"
    return {"TypeName": "self", "Model": stage_model, "Role": f"{idea_id} {stage} Executor"}


REFILL_DIR = "_refill"
_REFILL_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
_REFILL_VER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")


REFILL_BACKOFF_S = (1800.0, 14400.0)  # wait after a refill that added nothing new: first, cap (doubles in between)


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            rows.append(r)
    return rows


def _refill_backoff(bledger: dict[str, Any]) -> None:
    wait = min(REFILL_BACKOFF_S[1], max(REFILL_BACKOFF_S[0], 2 * float(bledger.get("refill_backoff_s") or 0)))
    bledger["refill_backoff_s"] = wait
    bledger["refill_retry_at"] = time.time() + wait


def _peer_pool_paths(peer_pools: tuple[str, ...], own: Path) -> list[Path]:
    """--peer-pool entries as files; a glob pattern (e.g. `_scratch/*/pool.jsonl`) also picks up search conversations
    opened later. This line's own pool is left out."""
    own_r, out = own.resolve(), []
    for pp in peer_pools:
        for x in (sorted(glob.glob(pp)) if glob.has_magic(pp) else [pp]):
            r = Path(x).resolve()
            if r != own_r and r not in out:
                out.append(r)
    return out


def _hypothesis_key(paper: Any) -> str:
    """Conservative exact match after punctuation/case normalization. Semantic overlap still needs scope review."""
    value = paper.get("hypothesis") if isinstance(paper, dict) else None
    return re.sub(r"[\W_]+", "", value.casefold()) if isinstance(value, str) else ""


def _ingest_refills(state_dir: Path, input_jsonl: Path, bledger: dict[str, Any], peer_pools: tuple[str, ...] = (),
                    repo_root: Path | None = None) -> bool:
    """Append the net-new candidates of each settled refill receipt to the pool, once per receipt. A receipt counts
    only if its request exists and the key matches (a host attempt only once promoted); a broken one is recorded with
    its error and skipped. A candidate is net-new when its id and its de-jargoned problem fingerprint are in neither
    this pool, this state, the peer pools nor the L0 tombstone ids. New requests also carry a paper hypothesis,
    never a pre-approved brief or plan. Empty receipts trigger a growing back-off."""
    rdir = state_dir / REFILL_DIR
    done = bledger.setdefault("refills", {})
    todo = [r for r in sorted(rdir.glob("*/refill.json")) if r.parent.name not in done] if rdir.is_dir() else []
    if not todo:
        return False
    text = input_jsonl.read_text(encoding="utf-8") if input_jsonl.is_file() else ""
    existing = _jsonl_rows(input_jsonl) + [r for pp in _peer_pool_paths(peer_pools, input_jsonl) for r in _jsonl_rows(pp)]
    known_ids = {p.name.upper() for p in state_dir.iterdir() if p.is_dir()}
    known_ids |= {str(r.get("id") or "").strip().upper() for r in existing}
    known_ids |= {t["id"].upper() for t in load_l0_tombstones(repo_root)}
    known_sigs = {_de_jargon_signature(r) for r in existing if r.get("topic") or r.get("brief")}
    hypotheses = {_hypothesis_key(r.get("paper")) for r in existing}
    # Candidates carry a topic only, so also match an older row on its topic alone (its brief changes the full one).
    known_sigs |= {_de_jargon_signature({"topic": r["topic"]}) for r in existing if isinstance(r.get("topic"), str)
                   and r["topic"].strip()}
    new_lines: list[str] = []
    changed = False
    for rec_p in todo:
        tag = rec_p.parent.name
        try:
            claim_p = rec_p.parent / "refill.claim.json"
            claim = json.loads(claim_p.read_text(encoding="utf-8")) if claim_p.is_file() else {}
        except (OSError, ValueError):
            claim = {}
        if isinstance(claim, dict) and claim.get("attempt") and claim.get("status") != "PROMOTED":
            continue  # a host attempt's receipt counts only once the host promoted it
        req_p = rec_p.parent / "refill.request.json"
        if not req_p.is_file():  # a stray receipt asked nothing of this state: record it, never back off for it
            done[tag] = {"added": [], "ignored": 0, "error": "no refill request in this state"}
            changed = True
            continue
        try:
            req = json.loads(req_p.read_text(encoding="utf-8"))
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            if not isinstance(rec, dict) or not isinstance(req, dict) or rec.get("key") != req.get("key"):
                raise ValueError("receipt does not answer a refill request of this state")
            if not isinstance(rec.get("candidates"), list):
                raise ValueError("candidates must be a list")
        except (OSError, ValueError) as exc:
            done[tag] = {"added": [], "ignored": 0, "error": str(exc)[:200]}
            _refill_backoff(bledger)
            changed = True
            continue
        added, ignored = [], 0
        rejected: dict[str, int] = {}
        for c in rec["candidates"]:
            c = c if isinstance(c, dict) else {}
            iid, ver, topic = str(c.get("id") or "").strip(), str(c.get("version") or "v1").strip(), c.get("topic")
            row = {"id": iid, "version": ver, "topic": topic.strip() if isinstance(topic, str) else ""}
            sig = _de_jargon_signature(row)
            if not (_REFILL_ID.fullmatch(iid) and _REFILL_VER.fullmatch(ver) and row["topic"]) \
                    or iid.upper() in known_ids or sig in known_sigs:
                ignored += 1
                continue
            if "paper_policy" in req:
                paper = c.get("paper")
                key = _hypothesis_key(paper)
                problem = batch.paper_problem(paper) if req["paper_policy"] == 1 else "unknown_policy"
                if not problem and (not key or key in hypotheses):
                    problem = "duplicate_hypothesis" if key else "hypothesis"
                if problem:
                    rejected[problem] = rejected.get(problem, 0) + 1
                    ignored += 1
                    continue
                hypotheses.add(key)
                row["paper"] = paper
            known_ids.add(iid.upper())
            known_sigs.add(sig)
            new_lines.append(json.dumps(dict(row, source=f"refill:{tag}"), ensure_ascii=False))
            added.append(iid)
        done[tag] = {"added": added, "ignored": ignored}
        if rejected:
            done[tag]["paper_rejections"] = rejected
        changed = True
        if added:
            bledger.pop("refill_backoff_s", None)
            bledger.pop("refill_retry_at", None)
        else:
            _refill_backoff(bledger)
    if new_lines:
        with input_jsonl.open("a", encoding="utf-8", newline="\n") as fp:  # one append: rows others add stay intact
            fp.write(("\n" if text and not text.endswith("\n") else "") + "\n".join(new_lines) + "\n")
    return changed


def _refill_tick(state_dir: Path, input_jsonl: Path, bledger: dict[str, Any], unstarted: int, refill_below: int,
                 peer_pools: tuple[str, ...], pool_ids: set[str], direction: str = "") -> dict[str, Any] | None:
    """Keep one refill request open while fewer than `refill_below` candidates wait unstarted. Returns the
    waiting entry for it (or for the back-off after an empty refill), or None when refill is off or not needed."""
    rdir = state_dir / REFILL_DIR
    tags = sorted(p.name for p in rdir.iterdir() if p.is_dir() and re.fullmatch(r"r\d+", p.name)) if rdir.is_dir() else []
    for tag in tags:
        if (rdir / tag / "refill.request.json").is_file() and not (rdir / tag / "refill.json").is_file():
            return {"id": REFILL_DIR, "version": tag, "action": "WAIT_REFILL", "budget_blocked": False}
    if refill_below <= 0 or unstarted >= refill_below:
        return None
    if time.time() < float(bledger.get("refill_retry_at") or 0):
        return {"id": REFILL_DIR, "version": "backoff", "action": "REFILL_BACKOFF", "budget_blocked": False,
                "retry_at": bledger["refill_retry_at"]}
    tag = f"r{max((int(t[1:]) for t in tags), default=0) + 1:03d}"
    atomic_write_json(rdir / tag / "refill.request.json", {
        "key": f"refill@{tag}", "stage": "refill", "pool": str(input_jsonl.resolve()), "state": str(state_dir),
        "want": min(4, max(2, refill_below - unstarted)), "pool_ids": sorted(pool_ids), "paper_policy": 1,
        "peer_pools": [str(x) for x in _peer_pool_paths(peer_pools, input_jsonl)], "direction": direction.strip(),
        "pending_leads": len(_leads_for_actions(state_dir)["leads"])})
    return {"id": REFILL_DIR, "version": tag, "action": "WAIT_REFILL", "budget_blocked": False}


LEADS_DONE = "leads_done.jsonl"
_NOT_IDEA_DIRS = ("review_outbox", "subagent_briefs", "_sim_queue")
_LEAD_FIELDS = ("topic", "evidence", "why_unsolved")


def pending_leads(state_dir: Path) -> list[dict[str, Any]]:
    """New problems stage agents found while working (optional `leads` in a scope/probe/confirm receipt) that the
    orchestrator has not settled with `lead-done` yet. Pure read; a malformed lead is skipped, never fails a receipt."""
    state_dir = state_dir.resolve()
    done_p = state_dir / LEADS_DONE
    done: set[str] = set()
    for line in done_p.read_text(encoding="utf-8").splitlines() if done_p.is_file() else []:
        if not line.strip():
            continue
        row = json.loads(line)  # torn tail -> ValueError, shown as leads_error by next-actions
        if not isinstance(row, dict) or not isinstance(row.get("lead_id"), str):
            raise ValueError(f"bad row in {LEADS_DONE}: {line[:80]!r}")
        done.add(row["lead_id"])
    out: list[dict[str, Any]] = []
    for rec_p in sorted(state_dir.glob("*/*/*.json")):
        iid, ver, stage = rec_p.parent.parent.name, rec_p.parent.name, rec_p.stem
        if stage not in batch.STAGES or iid in _NOT_IDEA_DIRS:
            continue  # official research receipts only (not claims, staged or attempt receipts, cards)
        try:
            leads = json.loads(rec_p.read_text(encoding="utf-8")).get("leads")
        except (OSError, ValueError, AttributeError):
            continue
        for n, lead in enumerate(leads[:3] if isinstance(leads, list) else []):
            if not isinstance(lead, dict) or not all(isinstance(lead.get(k), str) and lead[k].strip()
                                                     for k in _LEAD_FIELDS):
                continue
            lead_id = f"{iid}@{ver}/{stage}#{n}"
            if lead_id not in done:
                out.append({"lead_id": lead_id, **{k: lead[k].strip() for k in _LEAD_FIELDS}, "receipt": str(rec_p)})
    return out


def _leads_for_actions(state_dir: Path) -> dict[str, Any]:
    """Leads ride along with next-actions but must never cost a dispatch: requests are already claimed by now, so a
    damaged leads_done.jsonl only yields a warning (nothing is re-listed as pending; fix the file, then `leads`)."""
    try:
        return {"leads": pending_leads(state_dir)}
    except (OSError, ValueError) as exc:
        return {"leads": [], "leads_error": f"{state_dir / LEADS_DONE}: {exc}"}


def record_lead_decision(state_dir: Path, lead_id: str, decision: str) -> dict[str, Any]:
    """Settle one pending lead: `pooled:<new ID>` (entered the pool after dedup) or `dropped:<reason>`."""
    _guard_research_entry()
    kind, _, detail = decision.partition(":")
    if kind not in ("pooled", "dropped") or not detail.strip():
        raise ValueError("decision must be pooled:<new ID> or dropped:<reason>")
    state_dir = state_dir.resolve()
    with queue._state_lock(state_dir / "leads_done"):
        if lead_id not in {lead["lead_id"] for lead in pending_leads(state_dir)}:
            raise ValueError(f"no pending lead {lead_id!r} in {state_dir}")
        row = {"lead_id": lead_id, "decision": f"{kind}:{detail.strip()}",
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        done_p = state_dir / LEADS_DONE
        old = done_p.read_text(encoding="utf-8") if done_p.is_file() else ""
        old += "\n" if old and not old.endswith("\n") else ""
        atomic_write_text(done_p, old + json.dumps(row, ensure_ascii=False) + "\n")
    return row


def emit_next_actions(
    state_dir: Path,
    queue_dir: Path | None = None,
    subagent_model: str = "inherit",
) -> dict[str, Any]:
    """Emit self-contained per-idea subagent briefs to prevent O(N^2) single-window bloat.

    subagent_model: tier assigned ONLY to probe/confirm executor subagents (default 'inherit'; 'pro' = Neon).
    'scope' and authorized writing stages ('outline'/'draft'/'revise') always stay 'inherit' so nested
    novelty searchers and manuscript drafting are never downgraded. Validated before claiming any request."""
    _guard_research_entry()
    exec_model = _resolve_antigravity_subagent_model(subagent_model)
    state_dir = state_dir.resolve()
    qdir = (queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve())
    briefs_dir = state_dir / "subagent_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    actions: list[dict[str, Any]] = []
    for idir, vdir, stage, req_p, rec_p, claim_p in claimable_requests(state_dir):
        with queue._state_lock(vdir / f"{stage}.claim"):  # same lock the driver path uses
            if rec_p.is_file() or claim_p.is_file():
                continue
            req_obj = json.loads(req_p.read_text(encoding="utf-8"))
            atomic_write_json(claim_p, {"key": req_obj.get("key"), "stage": stage, "status": "DISPATCHED",
                                        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        iid = idir.name
        ver = vdir.name
        brief_md = briefs_dir / f"{iid}_{ver}_{stage}.md"
        atomic_write_text(brief_md, STAGE_BRIEF.get(stage, WRITE_BRIEF).format(
            iid=iid, ver=ver, stage=stage, req=req_p, rec=rec_p, key=req_obj.get("key"),
            runtime_scope_hint=_ANTIGRAVITY_SCOPE_HINT))
        actions.append({
            "type": "SUBAGENT_STAGE",
            "id": iid,
            "version": ver,
            "stage": stage,
            "subagent": _build_antigravity_subagent_action(iid, stage, exec_model),
            "request_path": str(req_p),
            "receipt_path": str(rec_p),
            "brief_path": str(brief_md),
        })

    rq_p = qdir / "review_queue.json"
    if rq_p.is_file():
        for item in queue._read_reviews(rq_p)["items"]:
            exp_dir = Path(item.get("exp_dir") or "/nonexistent").resolve()
            if item["status"] == "PENDING" and exp_dir.is_relative_to(state_dir):  # only this state's tickets
                actions.append({
                    "type": "PENDING_DUAL_REVIEW",
                    "id": item["idea_id"],
                    "role": item["role"],
                    "evidence_version": item["version"],
                    "target_hub_cid": _read_hub_uuid(qdir, item["role"]) or "UNREGISTERED_HUB",
                })
    return {"count": len(actions), "actions": actions, **_leads_for_actions(state_dir)}


# ---------------------------------------------------------------------------
# Runtime-neutral execution: generic actions, executor host and hub host
# (any CLI agent: the command template decides the runtime and the model)
# ---------------------------------------------------------------------------
STAGE_NEEDS = {
    "scope": ["web_search", "two_independent_searchers"],
    "probe": ["gpu_dispatch"],
    "confirm": ["gpu_dispatch"],
    "outline": ["write_authorized"], "draft": ["write_authorized"], "revise": ["write_authorized"],
    "refill": ["web_search"],
}
GENERIC_NOTE = (
    "\n- 交付契约（必读，含各阶段回执字段、类型和例子）：docs/AGENT_CONTRACT.md。只写上面给的回执路径（JSON 对象，UTF-8 无 BOM，"
    "先写同目录临时文件再 os.replace），原样带回 key；不要写正式回执、claim、队列，不要用 stdout 代交；全部成功才以 0 退出。\n"
    "- 两路查重必须互不共享上下文：没有子代理工具时，按 docs/AGENT_CONTRACT.md 的“两路独立查重”另起两个独立进程。\n"
    "- 远端派单只走 scripts/offline_queue/run_remote_experiment.py（见 scripts/offline_queue/REMOTE_RUN.md），超时保留 .pending 续收，"
    "不得换路径重派，也不得把基础设施故障写成科学 STOP。\n"
    "- 省 token：等远端作业只用这一条命令阻塞等到结束（加 --summarize）；命令还在跑时按工具允许的最长间隔等它的输出，"
    "不要短间隔反复查看、tail 日志或另写轮询脚本。读大 JSON 用 experiments/common/tier1_harness.py --summarize <path>，查接口用 tier1_harness.py --api 和 "
    "docs/API_CHEATSHEET.md，不整读 >30 KB 的源码和四张台账（用 ledger_cli.py）。\n"
)


GENERIC_NOTE_STANDALONE = (
    "\n- 交付契约：docs/AGENT_CONTRACT.md。本简报来自独立的 next-actions --format generic（没有 host 和 wrapper），"
    "上面给的回执路径就是正式回执：JSON 对象，UTF-8 无 BOM，先写临时文件再 os.replace，原样带回 key。\n"
)


def emit_generic_actions(state_dir: Path, queue_dir: Path | None = None, *, limit: int | None = None,
                         stages: tuple[str, ...] = ("confirm", "probe", "refill", "scope"),
                         only: set[tuple[str, str, str]] | None = None,
                         claimer: str = "generic", attempt: bool = False, with_leads: bool = True) -> dict[str, Any]:
    """Like next-actions but with no runtime-specific fields: stage, key, paths, brief and what the stage needs.
    Claims at most `limit` requests (confirm first, then probe, then scope), under the same lock as next-actions
    and the driver path; never hands one request out twice. `only` restricts claims to (id, version, stage)
    triples the current run is actually waiting on, so stray request files are never picked up.
    With attempt=True the agent gets its own attempt receipt path; the host promotes it after checking the key."""
    _guard_research_entry()
    import uuid
    state_dir = state_dir.resolve()
    qdir = (queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve())
    briefs_dir = state_dir / "subagent_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    order = {st: i for i, st in enumerate(stages)}
    candidates = sorted((c for c in claimable_requests(state_dir) if c[2] in order
                         and (only is None or (c[0].name, c[1].name, c[2]) in only)), key=lambda c: order[c[2]])
    actions: list[dict[str, Any]] = []
    for idir, vdir, stage, req_p, rec_p, claim_p in candidates:
        if limit is not None and len(actions) >= limit:
            break
        att = uuid.uuid4().hex[:12] if attempt else ""
        att_rec = vdir / f"{stage}.attempt-{att}.json" if attempt else rec_p
        with queue._state_lock(vdir / f"{stage}.claim"):
            if rec_p.is_file() or claim_p.is_file():
                continue
            req_obj = json.loads(req_p.read_text(encoding="utf-8"))
            atomic_write_json(claim_p, {"key": req_obj.get("key"), "stage": stage, "status": "DISPATCHED",
                                        "claimer": claimer, "attempt": att, "attempt_receipt": str(att_rec),
                                        "attempt_exit": str(vdir / f"{stage}.attempt-{att}.exit.json") if attempt else "",
                                        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        brief_md = briefs_dir / f"{idir.name}_{vdir.name}_{stage}{'_' + att if att else ''}.md"
        atomic_write_text(brief_md, STAGE_BRIEF.get(stage, WRITE_BRIEF).format(
            iid=idir.name, ver=vdir.name, stage=stage, req=req_p, rec=att_rec, key=req_obj.get("key"),
            runtime_scope_hint="，两路检索互不共享上下文") + (GENERIC_NOTE if attempt else GENERIC_NOTE_STANDALONE))
        actions.append({"type": "STAGE", "id": idir.name, "version": vdir.name, "stage": stage,
                        "key": req_obj.get("key"), "needs": STAGE_NEEDS.get(stage, []), "attempt": att,
                        "request_path": str(req_p), "receipt_path": str(att_rec), "official_receipt": str(rec_p),
                        "brief_path": str(brief_md), "claim_path": str(claim_p)})
    return {"count": len(actions), "actions": actions, "queue_dir": str(qdir),
            **(_leads_for_actions(state_dir) if with_leads else {})}


def _agent_argv(template: str, **fields: str) -> list[str]:
    """A JSON array is taken as the exact argv (safest on Windows: '["C:\\\\Program Files\\\\gpt\\\\agent.exe", "{brief}"]').
    Otherwise the template is split first and substituted after, so a path with spaces stays one argument.
    Never goes through a shell."""
    import shlex
    t = template.strip()
    if t.startswith("["):
        parts = json.loads(t)
        if not isinstance(parts, list) or not parts or not all(isinstance(x, str) for x in parts):
            raise ValueError("agent argv JSON must be a non-empty list of strings")
    elif os.name == "nt":
        parts = [x[1:-1] if len(x) >= 2 and x[0] == x[-1] == '"' else x for x in shlex.split(t, posix=False)]
    else:
        parts = shlex.split(t)
    return [part.format(**fields) for part in parts]


def _check_agent_template(template: str, fields: tuple[str, ...]) -> None:
    import shutil
    argv = _agent_argv(template, **{f: f"<{f}>" for f in fields})
    exe = argv[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        raise ValueError(f"agent executable not found: {exe}")


class _HostLock:
    """Non-blocking OS lock on its own file: one host per state, one hub host per queue+role.
    A second process fails at once instead of waiting."""

    def __init__(self, path: Path):
        self.path = path
        self.fp = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.fp.seek(0)
                msvcrt.locking(self.fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fp.close()
            raise RuntimeError(f"another host already owns {self.path}")
        return self

    def __exit__(self, *_):
        self.fp.close()


def _open_claims(state_dir: Path) -> dict[str, dict[str, Any]]:
    """Claims not yet settled: in-flight (DISPATCHED/RUNNING) or frozen (NEEDS_RECONCILE). For host attempts, an
    official receipt that the host did not promote is moved aside and the claim frozen (an agent wrote it directly)."""
    out: dict[str, dict[str, Any]] = {}
    for c in state_dir.glob("*/*/*.claim.json"):
        try:
            info = json.loads(c.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {"status": "UNREADABLE"}
        official = c.with_name(c.name.replace(".claim.json", ".json"))
        if info.get("status") == "PROMOTED" or (official.exists() and not info.get("attempt")):
            continue
        if official.exists():
            with queue._state_lock(c.with_name(c.name.replace(".claim.json", ".claim"))):
                if official.exists():
                    official.replace(official.with_name(official.name + f".bypass-{int(time.time())}"))
                info = dict(info, status="NEEDS_RECONCILE",
                            note="official receipt written outside the host's promotion; moved aside, check before retrying")
                atomic_write_json(c, info)
        out[str(c)] = info
    return out


def _attempt_exit(info: dict[str, Any]) -> int | None:
    """Exit code the attempt wrapper recorded for this exact attempt, or None if it has not finished."""
    p = info.get("attempt_exit")
    if not p or not Path(p).is_file():
        return None
    try:
        rec = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec.get("rc") if isinstance(rec, dict) and rec.get("attempt") == info.get("attempt") else None


def _receipt_problem(stage: str, rec: dict[str, Any]) -> str:
    """Structure docs/AGENT_CONTRACT.md requires from each stage receipt. '' when acceptable. A scientific stop
    (covered brief, failed probe) or an honest HOLD (brief fields written as 未知, no plan) is acceptable."""
    num, present = batch.number, batch.present
    if rec.get("status") == "NEEDS_RECONCILE":
        return "attempt explicitly needs reconciliation; no scientific result"
    if stage == "scope":
        b = rec.get("brief")
        if not isinstance(b, dict) or not isinstance(b.get("covered"), bool):
            return "scope receipt needs brief with boolean covered"
        missing = [k for k in batch.BRIEF if not isinstance(b.get(k), str) or not b[k].strip()]
        if missing:
            return f"brief must write every field (use 未知 when unknown): {','.join(missing)}"
        complete = all(present(b.get(k)) for k in batch.BRIEF)
        review = b.get("paper_review")
        if isinstance(review, dict) and review.get("verdict") == "hold" and "plan" not in rec:
            return ""
        if b["covered"] is False and complete:
            if not isinstance(rec.get("plan"), dict) or not batch.ready(rec["plan"]) or not present(rec["plan"].get("experiment")):
                return "uncovered brief with full evidence needs a complete plan (experiment/axis/unit/guard/split/stop, numeric target>=minimum, cost_cap>=0)"
    elif stage == "probe":
        pr = rec.get("probe")
        if not isinstance(pr, dict) or not isinstance(pr.get("duel_passed"), bool) or not present(pr.get("source")):
            return "probe receipt needs probe.duel_passed (boolean) and probe.source"
        inp = pr.get("inputs")
        need = ("oracle_or_nominal_sr", "baseline_srs", "probe_seeds", "tier1_holdout_seeds", "probe_state_ids", "holdout_state_ids")
        if not isinstance(inp, dict) or any(k not in inp for k in need):
            return f"probe.inputs needs {','.join(need)}"
        if not pr["duel_passed"] and not (num(pr.get("cost")) and pr["cost"] >= 0):
            return "failed probe needs probe.cost (GPUh spent so far, >= 0)"
        if pr["duel_passed"]:
            pl = rec.get("pilot")
            if not isinstance(pl, dict) or not isinstance(pl.get("passed"), bool) or not present(pl.get("source")) \
                    or not (num(pl.get("cost")) and num(pl.get("confirm_cost_cap"))):
                return "passed probe needs pilot with passed/source/cost/confirm_cost_cap"
    elif stage == "confirm":
        r = rec.get("result")
        ci = r.get("ci") if isinstance(r, dict) else None
        if not isinstance(r, dict) or not num(r.get("estimate")) or not num(r.get("cost")) or not (
                isinstance(ci, list) and len(ci) == 2 and all(map(num, ci)) and ci[0] <= ci[1]) \
                or not isinstance(r.get("guard_ok"), bool) or not all(present(r.get(k)) for k in ("headline", "source", "worst")):
            return "confirm receipt needs result with headline/source/worst, numeric estimate/cost, ordered two-number ci, boolean guard_ok"
    elif stage == "refill" and not isinstance(rec.get("candidates"), list):
        return "refill receipt needs candidates (a list, may be empty)"
    return ""


def _promote(claim_p: Path, info: dict[str, Any]) -> bool:
    """Move a finished attempt's receipt to the official path only after the attempt exited 0 and the receipt
    answers this claim's key and attempt."""
    if _attempt_exit(info) != 0:
        return False
    att = info.get("attempt_receipt")
    if not att or not Path(att).is_file():
        return False
    try:
        rec = json.loads(Path(att).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict) or rec.get("key") != info.get("key"):
        return False
    problem = _receipt_problem(info.get("stage", ""), rec)
    official = claim_p.with_name(claim_p.name.replace(".claim.json", ".json"))
    with queue._state_lock(claim_p.with_name(claim_p.name.replace(".claim.json", ".claim"))):
        try:
            now = json.loads(claim_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if (now.get("attempt") != info.get("attempt") or now.get("key") != rec.get("key")
                or now.get("status") not in ("DISPATCHED", "RUNNING")):
            return False  # the claim moved on to another attempt meanwhile
        if problem:
            note = problem if rec.get("status") == "NEEDS_RECONCILE" else f"malformed receipt: {problem}"
            atomic_write_json(claim_p, dict(now, status="NEEDS_RECONCILE", exit_code=0, note=note))
            return False
        if official.exists():
            official.replace(official.with_name(official.name + f".bypass-{int(time.time())}"))
            atomic_write_json(claim_p, dict(now, status="NEEDS_RECONCILE",
                                            note="official receipt appeared outside the host's promotion; moved aside"))
            return False
        atomic_write_json(official, rec)
        atomic_write_json(claim_p, dict(now, status="PROMOTED"))
    return True


def run_host(input_jsonl: Path, *, agent_cmd: str, max_agents: int = 2, interval: float = 60.0,
             timeout: float = 14400.0, agent_timeout: float = 6 * 3600.0, **kw: Any) -> dict[str, Any]:
    """Executor host for runtimes without subagent tools (e.g. a GPT command line), zero model tokens itself.
    Each pass: one run-batch; finished attempts are promoted (key-checked) to official receipts; open claims —
    including those left by an earlier host — occupy agent slots until their receipt lands; only requests the
    current run waits on are claimed. An agent that exits without a valid receipt freezes its claim as
    NEEDS_RECONCILE (slot and budget kept, no automatic re-dispatch, listed on every start)."""
    _guard_research_entry()
    _check_agent_template(agent_cmd, ("brief", "request", "receipt"))
    state_dir = Path(kw["state_dir"]).resolve()
    qd = kw.get("queue_dir")
    qdir = Path(qd).resolve() if qd else queue.STATE_DIR.resolve()
    logs = state_dir / "agent_logs"
    with _HostLock(state_dir / "orchestrator.host"):
        logs.mkdir(parents=True, exist_ok=True)
        procs: dict[str, tuple[Any, float]] = {}
        started: list[str] = []
        deadline = time.monotonic() + timeout
        env = {**os.environ, "AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_QUEUE_DIR": str(qdir),
               "AUTO_RESEARCH_AGENT_CMD": agent_cmd}
        while True:
            changed = False
            # Every attempt runs under a wrapper that records its exit code. Promote only on rc 0 with a matching
            # receipt; any other finished attempt freezes. Unfinished attempts (ours or an earlier host's) keep
            # their slot. Our wrapper timing out is killed and frozen.
            for cp, info in _open_claims(state_dir).items():
                if info.get("status") not in ("DISPATCHED", "RUNNING"):
                    continue
                if cp in procs and procs[cp][0].poll() is None and time.monotonic() - procs[cp][1] >= agent_timeout + 120:
                    procs[cp][0].kill()  # the wrapper itself is stuck past its own agent timeout
                    procs[cp][0].wait()
                rc = _attempt_exit(info)
                own_dead = cp in procs and procs[cp][0].poll() is not None
                if rc is None and not own_dead:
                    continue
                procs.pop(cp, None)
                changed = True
                if rc != 0 or not _promote(Path(cp), info):
                    claim = Path(cp)
                    with queue._state_lock(claim.with_suffix("")):
                        if not claim.is_file():
                            continue
                        cur = json.loads(claim.read_text(encoding="utf-8"))
                        if (cur.get("status") in ("RUNNING", "DISPATCHED")
                                and cur.get("attempt") == info.get("attempt") and cur.get("key") == info.get("key")):
                            atomic_write_json(claim, dict(cur, status="NEEDS_RECONCILE", exit_code=rc,
                                                           note="attempt did not finish cleanly with a valid receipt; check remote jobs before retrying"))
            res = run_batch_orchestrator(input_jsonl, **kw)
            open_claims = _open_claims(state_dir)
            frozen = sorted(k for k, v in open_claims.items() if v.get("status") == "NEEDS_RECONCILE")
            done = res.get("status") in ("COMPLETED", "BUDGET_EXHAUSTED")
            out = {"started": started, "needs_reconcile": frozen, "open_claims": sorted(open_claims),
                   "isolated_errors": res.get("isolated_errors", []), "summary_path": res.get("summary_path")}
            if done and not open_claims:
                # Scientific STOP/HOLD cards are a success; an isolated (broken) item is not.
                return dict(out, status="COMPLETED_WITH_ERRORS" if out["isolated_errors"] else res.get("status"))
            if time.monotonic() >= deadline:
                return dict(out, status="NEEDS_RECONCILE" if frozen and len(frozen) == len(open_claims) else "TIMEOUT")
            waiting = {(w["id"], w["version"], w["action"][5:].lower()) for w in res.get("waiting", [])
                       if w.get("action") in ("WAIT_SCOPE", "WAIT_PROBE", "WAIT_CONFIRM", "WAIT_REFILL")}
            while waiting and max_agents - len(_open_claims(state_dir)) > 0:
                acts = emit_generic_actions(state_dir, qdir, limit=1, only=waiting, claimer="host", attempt=True,
                                            with_leads=False)["actions"]
                if not acts:
                    break
                act = acts[0]  # claim one, start it, then the next: a failed start leaves nothing half-claimed
                brief = Path(act["brief_path"]).read_text(encoding="utf-8")
                log = open(logs / f"{act['id']}_{act['version']}_{act['stage']}_{act['attempt']}.log", "a",
                           encoding="utf-8")
                claim0 = json.loads(Path(act["claim_path"]).read_text(encoding="utf-8"))
                try:
                    argv = _agent_argv(agent_cmd, brief=act["brief_path"], request=act["request_path"],
                                       receipt=act["receipt_path"])
                    proc = subprocess.Popen(
                        [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_attempt",
                         claim0["attempt"], claim0["attempt_exit"], str(agent_timeout), "--", *argv],
                        stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                        env=env)
                except OSError:
                    Path(act["claim_path"]).unlink(missing_ok=True)  # never started: release, then stop
                    raise
                try:
                    proc.stdin.write(brief)
                    proc.stdin.close()
                except OSError:
                    pass
                claim = json.loads(Path(act["claim_path"]).read_text(encoding="utf-8"))
                atomic_write_json(Path(act["claim_path"]), dict(claim, status="RUNNING", host_pid=os.getpid(),
                                                                agent_pid=proc.pid))
                procs[act["claim_path"]] = (proc, time.monotonic())
                started.append(f"{act['id']}@{act['version']}:{act['stage']}")
                changed = True
            if not changed:
                time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


HUB_BRIEF = {
    "auditor": (
        "# 初审单 {idea_id} · {evidence_version}\n"
        "- 证据：`{evidence_path}`（确认前证据包）。沿 source 复核原始数据、同预算强基线、探针与 Tier-1、剩余预算，不读执行者自述\n"
        "- 只交文件，不要自己结单：把 {{\"idea_id\": \"{idea_id}\", \"role\": \"auditor\", \"evidence_version\": \"{evidence_version}\", "
        "\"attempt\": \"{attempt}\", \"verdict\": \"PASS|HOLD|STOP\", \"report\": \"<报告路径>\", \"reason\": \"一行理由\"}} "
        "无 BOM 写到 `{verdict_path}`。宿主核对后统一结单\n"
        "- 不写代码，不跑实验，不写论文。字段与例子见 {contract}，票据在 `{ticket_path}`\n"),
    "controller": (
        "# 总控单 {idea_id} · {evidence_version}\n"
        "- 证据：`{evidence_path}`（含 Tier-2 实际结果）。核对原始文件、清单数值、最强反例和最差切片\n"
        "- PASS 时把复核写到 `{checks_path}`（不是正式位置，宿主核对后再放到正式位置）：independent/fair/replayed/novel/holdout（true/false）、"
        "objection、report，evidence_version=`{evidence_version}`，reviewer=`{reviewer}`；有效反例写 refuted=true，只剩一个疑点写 one_test\n"
        "- 再把 {{\"idea_id\": \"{idea_id}\", \"role\": \"controller\", \"evidence_version\": \"{evidence_version}\", \"attempt\": \"{attempt}\", "
        "\"verdict\": \"PASS|HOLD|STOP\", \"report\": \"<报告路径>\", \"reason\": \"一行理由\"}} 无 BOM 写到 `{verdict_path}`。"
        "不要自己结单。WRITE_CANDIDATE 不自动写。字段与例子见 {contract}，票据在 `{ticket_path}`\n"),
}
HUB_BACKOFF = (60.0, 300.0)  # after the 1st and 2nd failed attempt; the 3rd stops automatic retries
_NEVER = 4102444800.0


def _hub_attempt(role: str, t: dict[str, Any], agent_cmd: str, briefs: Path, qdir: Path, env: dict[str, str],
                 agent_timeout: float) -> tuple[str, str]:
    """One ticket, one attempt in its own directory. Returns (outcome, detail): resolved / stale / error."""
    import uuid
    attempt = uuid.uuid4().hex[:12]
    reviewer = _read_hub_uuid(qdir, role)  # re-read: the hub may have been replaced
    if not reviewer:
        return "error", f"{batch.HUB_FILES[role]} is not set"
    adir = briefs / f"{role}_{t['idea_id']}_{t['evidence_version']}" / attempt
    adir.mkdir(parents=True, exist_ok=True)
    verdict_p, checks_p = adir / "verdict.json", adir / "checks.json"
    fields = dict(t, reviewer=reviewer, attempt=attempt, verdict_path=verdict_p, checks_path=checks_p,
                  ticket_path=adir / "ticket.json", contract=ROOT / "docs" / "AGENT_CONTRACT.md")
    brief_p = adir / "brief.md"
    atomic_write_text(brief_p, HUB_BRIEF[role].format(**fields))
    ticket_p = adir / "ticket.json"
    atomic_write_json(ticket_p, {k: str(v) for k, v in fields.items()})
    try:
        rc = subprocess.run(_agent_argv(agent_cmd, brief=str(brief_p), ticket=str(ticket_p), verdict=str(verdict_p),
                                        attempt_dir=str(adir), hub_briefs=str(briefs)),
                            input=brief_p.read_text(encoding="utf-8"), text=True, encoding="utf-8", env=env,
                            timeout=agent_timeout, capture_output=True).returncode
    except subprocess.TimeoutExpired:
        return "error", "agent timed out"
    if rc != 0:
        return "error", f"agent exited {rc}"
    v = json.loads(verdict_p.read_text(encoding="utf-8"))
    if not isinstance(v, dict):
        raise ValueError("verdict.json is not an object")
    for k, want in (("idea_id", t["idea_id"]), ("role", role), ("evidence_version", t["evidence_version"]),
                    ("attempt", attempt)):
        if v.get(k) != want:
            raise ValueError(f"verdict {k}={v.get(k)!r} does not match this ticket ({want!r})")
    verdict = v.get("verdict")
    if verdict not in ("PASS", "HOLD", "STOP"):
        raise ValueError(f"verdict must be PASS/HOLD/STOP, got {verdict!r}")
    ck = None
    if role == "controller" and verdict == "PASS":
        ck = json.loads(checks_p.read_text(encoding="utf-8"))
        if not isinstance(ck, dict) or ck.get("evidence_version") != t["evidence_version"]:
            raise ValueError("checks.json does not match this ticket")
        bad = [k for k in ("independent", "fair", "replayed", "novel", "holdout") if not isinstance(ck.get(k), bool)]
        bad += [k for k in ("objection", "report") if not batch.present(ck.get(k))]
        if "refuted" in ck and not isinstance(ck["refuted"], bool):
            bad.append("refuted")
        ot = ck.get("one_test")
        if "one_test" in ck and not (isinstance(ot, dict) and all(batch.present(ot.get(k)) for k in ("test", "if_pass", "if_fail"))
                                   and batch.number(ot.get("cost_cap"))):
            bad.append("one_test")
        if bad:
            raise ValueError(f"checks.json fields missing or wrong type: {','.join(bad)}")

    def publish(rec: dict[str, Any]) -> None:
        # Runs inside the queue lock, only for the still-PENDING ticket of exactly this version.
        if Path(rec.get("exp_dir") or "").resolve() != Path(t["state_dir"]).resolve():
            raise queue.ResolveRefused("ticket now points at another state")
        if _read_hub_uuid(qdir, role) != reviewer:
            raise queue.ResolveRefused("hub identity changed during the review")
        if ck is not None:
            if ck.get("reviewer") != reviewer:
                raise queue.ResolveRefused("checks reviewer is not the current hub")
            atomic_write_json(Path(t["state_dir"]) / "checks.json", ck)

    with redirect_stdout(io.StringIO()):
        res_rc = queue.manage_review_queue("resolve", t["idea_id"], role, version=t["evidence_version"],
                                           verdict=verdict, note=str(v.get("report") or verdict_p),
                                           before_resolve=publish)
    if res_rc == 3:
        return "stale", "ticket superseded or already resolved differently"
    if res_rc == 5:
        return "error", "refused at resolve time (identity or state changed)"
    if res_rc != 0:
        raise ValueError(f"resolve failed rc={res_rc}")
    return "resolved", verdict


def run_hub_host(role: str, *, agent_cmd: str, queue_dir: Path | None = None, interval: float = 30.0,
                 timeout: float = 14400.0, agent_timeout: float = 3 * 3600.0, once: bool = False,
                 backoff: tuple[float, ...] = HUB_BACKOFF) -> dict[str, Any]:
    """Hub host for runtimes without send_message. The agent runs with read-only permission (AUTO_RESEARCH_MODE=
    review) and only writes files in its own attempt directory; the host checks rc, ticket identity, attempt and
    (for a controller PASS) checks.json, then places checks and resolves itself. Failed tickets back off 60 s,
    300 s, then stop with one alert; stale tickets are not retried; other tickets go on."""
    _guard_research_entry()
    if role not in HUB_BRIEF:
        raise ValueError("role must be auditor or controller")
    _check_agent_template(agent_cmd, ("brief", "ticket", "verdict", "attempt_dir", "hub_briefs"))
    qdir = queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve()
    handled: list[dict[str, Any]] = []
    alerts: list[str] = []
    with _patch_attr(queue, "STATE_DIR", qdir), _patch_attr(queue, "REVIEW_QUEUE_FILE", qdir / "review_queue.json"), \
            _HostLock(qdir / f"hub_{role}.host"):
        briefs = qdir / "hub_briefs"
        briefs.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout
        env = {**os.environ, "AUTO_RESEARCH_MODE": "review", "AUTO_RESEARCH_QUEUE_DIR": str(qdir)}
        while True:
            try:
                tickets = queue.pending_reviews(role)
            except (OSError, ValueError) as exc:
                return {"role": role, "handled": handled, "alerts": alerts + [f"queue unreadable: {exc}"], "rc": 4}
            for t in tickets:
                queue.mark_review_seen(t, time.time() + agent_timeout)  # in progress: not offered again meanwhile
                try:
                    outcome, detail = _hub_attempt(role, t, agent_cmd, briefs, qdir, env, agent_timeout)
                except Exception as exc:  # one bad ticket must not stop the next
                    outcome, detail = "error", f"{type(exc).__name__}: {exc}"
                if outcome == "error":
                    prior = queue.mark_review_seen(t, 0, detail)
                    wait = backoff[prior - 1] if prior - 1 < len(backoff) else None
                    queue.mark_review_seen(t, time.time() + wait if wait is not None else _NEVER)
                    if wait is None:
                        alerts.append(f"{t['idea_id']} {role} {t['evidence_version'][:12]}: stopped after {prior} failures ({detail})")
                elif outcome == "stale":
                    queue.mark_review_seen(t, _NEVER)
                handled.append({"idea_id": t["idea_id"], "evidence_version": t["evidence_version"],
                                "outcome": outcome, "detail": detail})
            if once or time.monotonic() >= deadline:
                return {"role": role, "handled": handled, "alerts": alerts, "rc": 0}
            if not tickets:
                time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def attempt_wrapper_main(argv: list[str]) -> int:
    """`_attempt <attempt> <exit_path> <timeout_s> -- <agent argv>`: run the agent, enforce its timeout itself
    (kill the agent, record a non-zero exit) and record the exit code for this attempt, so any later host can tell
    a clean finish from a crash even if the host that started it is gone. The agent's own PID is recorded next to
    the exit file while it runs; processes the agent spawned itself may outlive a kill: check before retrying."""
    attempt, exit_path, limit = argv[0], Path(argv[1]), float(argv[2])
    agent = argv[4:] if len(argv) > 3 and argv[3] == "--" else argv[3:]
    run_p = exit_path.with_name(exit_path.name.replace(".exit.json", ".run.json"))
    try:
        proc = subprocess.Popen(agent, stdin=sys.stdin)
    except OSError as exc:
        sys.stderr.write(f"agent failed to start: {exc}\n")
        rc = 127
    else:
        atomic_write_json(run_p, {"attempt": attempt, "agent_pid": proc.pid, "wrapper_pid": os.getpid()})
        try:
            rc = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -9
    atomic_write_json(exit_path, {"attempt": attempt, "rc": rc, "pid": os.getpid(),
                                  "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return rc


_BUDGET_HELP = "本批 GPUh 上限；默认不设上限（钱磊 2026-12-16：额度默认全开），需要临时限额时再给非负数"


def _budget_arg(text: str) -> float:
    v = float(text)
    if v != math.inf and not (math.isfinite(v) and v >= 0):
        raise argparse.ArgumentTypeError("--batch-budget-gpuh must be >= 0 (omit it for no cap)")
    return v
_REFILL_HELP = "未开始的候选少于这个数就发一张 0-GPU 补题单（refill）；不限额的 live 批次默认等于 --max-active，限额批次与 simulator 默认 0；0 关闭"
_PEER_HELP = "其他线的候选池路径或通配（如 _scratch/*/pool.jsonl，之后新开的对话也算进来），补题时只读去重；可重复"
_DIRECTION_HELP = "本对话的调研方向（一句话）；补题只在这个方向内找。不给则方向不设限"


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "_attempt":
        return attempt_wrapper_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "_worker":
        return worker_entry_main(raw_argv[1:])

    p = argparse.ArgumentParser(description="Auto-Research 本地批处理消费者、只读审核提取器与版本绑定写作派发器")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("survey", help="只读调研候选去重（含 L0 墓碑碰撞）与最低证伪成本排序（0 训练/0 入队）")
    ps.add_argument("input", type=Path)
    ps.add_argument("--out-md", type=Path)

    pa = sub.add_parser("audit-incoming", help="只读提取已有目录/JSON/日志可核字段并出具 8 行结果卡（0 注册/0 训练/0 写稿）")
    pa.add_argument("targets", nargs="+", type=Path)
    pa.add_argument("--out-md", type=Path)

    pr = sub.add_parser("run-batch", help="端到端自动批量探索、请求消费、防重派恢复、版本化双审与交卡汇总")
    pr.add_argument("input", type=Path)
    pr.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    pr.add_argument("--queue-dir", type=Path, help="隔离队列目录（默认使用生产 offline-queue）")
    pr.add_argument("--work-root", type=Path, default=ROOT)
    pr.add_argument("--max-active", type=int, default=6)
    pr.add_argument("--batch-budget-gpuh", type=_budget_arg, default=math.inf, help=_BUDGET_HELP)
    pr.add_argument("--refill-below", type=int, default=None, help=_REFILL_HELP)
    pr.add_argument("--peer-pool", action="append", default=[], help=_PEER_HELP)
    pr.add_argument("--direction", default="", help=_DIRECTION_HELP)
    pr.add_argument("--backend", choices=("live", "sim"), default="live")
    pr.add_argument("--sim-spec", type=Path)
    pr.add_argument("--live-driver", type=Path)
    pr.add_argument("--retire", nargs=2, metavar=("LANE", "CID"))
    pr.add_argument("--stop-after-ticks", type=int, default=0)
    pr.add_argument("--max-ticks", type=int, default=80)

    pw = sub.add_parser("write-selected", help="按用户点名课题列表自动绑定冻结结果哈希并执行指定范围写作")
    pw.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    pw.add_argument("--ideas", required=True, help="逗号分隔的课题 ID 列表，如 CAND-01,CAND-02（可带 :v1）")
    pw.add_argument("--scope", choices=("outline", "draft", "revise"), required=True)
    pw.add_argument("--version", default="")
    pw.add_argument("--work-root", type=Path, default=ROOT)
    pw.add_argument("--queue-dir", type=Path)
    pw.add_argument("--backend", choices=("live", "sim"), default="live")
    pw.add_argument("--sim-spec", type=Path)
    pw.add_argument("--live-driver", type=Path)

    pwt = sub.add_parser("watch", help="编排窗唯一的零 token 等待：回执/本 state 审稿变化才重跑 run-batch，有新请求/新审单/交卡/异常/预算耗尽才返回")
    pwt.add_argument("input", type=Path)
    pwt.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    pwt.add_argument("--queue-dir", type=Path)
    pwt.add_argument("--work-root", type=Path, default=ROOT)
    pwt.add_argument("--max-active", type=int, default=6)
    pwt.add_argument("--batch-budget-gpuh", type=_budget_arg, default=math.inf, help=_BUDGET_HELP)
    pwt.add_argument("--refill-below", type=int, default=None, help=_REFILL_HELP)
    pwt.add_argument("--peer-pool", action="append", default=[], help=_PEER_HELP)
    pwt.add_argument("--direction", default="", help=_DIRECTION_HELP)
    pwt.add_argument("--backend", choices=("live", "sim"), default="live")
    pwt.add_argument("--live-driver", type=Path)
    pwt.add_argument("--interval", type=float, default=60.0)
    pwt.add_argument("--timeout", type=float, default=14400.0)

    ph = sub.add_parser("host", help="无子代理工具的运行时（如 GPT 命令行）用：零 token 推进批次，按命令模板为每个请求起一个 agent 进程")
    ph.add_argument("input", type=Path)
    ph.add_argument("--agent-cmd", required=True, help="命令模板，可用 {brief}/{request}/{receipt}；简报同时经 stdin 传入")
    ph.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    ph.add_argument("--queue-dir", type=Path)
    ph.add_argument("--work-root", type=Path, default=ROOT)
    ph.add_argument("--max-active", type=int, default=6)
    ph.add_argument("--max-agents", type=int, default=2)
    ph.add_argument("--batch-budget-gpuh", type=_budget_arg, default=math.inf, help=_BUDGET_HELP)
    ph.add_argument("--refill-below", type=int, default=None, help=_REFILL_HELP)
    ph.add_argument("--peer-pool", action="append", default=[], help=_PEER_HELP)
    ph.add_argument("--direction", default="", help=_DIRECTION_HELP)
    ph.add_argument("--interval", type=float, default=60.0)
    ph.add_argument("--timeout", type=float, default=14400.0)

    phh = sub.add_parser("hub-host", help="无 send_message 的运行时当初审/总控：零 token 等本角色新单，每单起一个 agent 进程")
    phh.add_argument("--role", required=True, choices=("auditor", "controller"))
    phh.add_argument("--agent-cmd", required=True, help="命令模板，可用 {brief}/{ticket}/{verdict}/{attempt_dir}/{hub_briefs}；单据简报同时经 stdin 传入")
    phh.add_argument("--queue-dir", type=Path)
    phh.add_argument("--interval", type=float, default=30.0)
    phh.add_argument("--timeout", type=float, default=14400.0)
    phh.add_argument("--once", action="store_true")

    pn = sub.add_parser("next-actions", help="导出当前待执行阶段的单题隔离 self 子代理简报（防单窗多题上下文滚雪球）")
    pn.add_argument("--subagent-model", default="inherit", help="probe/confirm 执行子代理档位（默认 inherit；pro=Neon，禁 flash/flash_lite）；scope、写作与初审/总控保持 inherit")
    pn.add_argument("--limit", type=int, default=None, help="配合 --format generic：本次最多领取几个请求")
    pn.add_argument("--format", choices=("antigravity", "generic"), default="antigravity",
                    help="generic：不含运行时专有字段，给任意运行时的适配器使用")
    pn.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    pn.add_argument("--queue-dir", type=Path)

    pld = sub.add_parser("lead-done", help="记下编排窗对一条新线索的处理：pooled:<新题号> 或 dropped:<理由>")
    pld.add_argument("--state", type=Path, required=True)
    pld.add_argument("--lead-id", required=True)
    pld.add_argument("--decision", required=True)

    pll = sub.add_parser("leads", help="只读列出各阶段回执报上来、还没 lead-done 的新线索（不认领任何阶段单）")
    pll.add_argument("--state", type=Path, required=True)

    args = p.parse_args(raw_argv)
    if getattr(args, "refill_below", 0) is None:  # on by default for uncapped live batches only
        args.refill_below = args.max_active if getattr(args, "backend", "live") == "live" \
            and args.batch_budget_gpuh == math.inf else 0

    if args.cmd == "leads":
        print(json.dumps(pending_leads(args.state), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "lead-done":
        print(json.dumps(record_lead_decision(args.state, args.lead_id, args.decision), ensure_ascii=False))
        return 0

    if args.cmd == "watch":
        out = watch_batch(args.input, state_dir=args.state, queue_dir=args.queue_dir, work_root=args.work_root,
                          max_active=args.max_active, batch_budget_gpuh=args.batch_budget_gpuh, backend=args.backend,
                          live_driver=args.live_driver, interval=args.interval, timeout=args.timeout,
                          refill_below=args.refill_below, peer_pools=tuple(args.peer_pool), direction=args.direction)
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out.get("wake") else 3

    if args.cmd == "next-actions":
        out = (emit_generic_actions(args.state, args.queue_dir, limit=args.limit) if args.format == "generic"
               else emit_next_actions(args.state, args.queue_dir, args.subagent_model))
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "host":
        out = run_host(args.input, agent_cmd=args.agent_cmd, max_agents=args.max_agents, interval=args.interval,
                       timeout=args.timeout, state_dir=args.state, queue_dir=args.queue_dir, work_root=args.work_root,
                       max_active=args.max_active, batch_budget_gpuh=args.batch_budget_gpuh,
                       refill_below=args.refill_below, peer_pools=tuple(args.peer_pool), direction=args.direction)
        print(json.dumps(out, ensure_ascii=False))
        return {"COMPLETED": 0, "BUDGET_EXHAUSTED": 0, "TIMEOUT": 3}.get(out["status"], 5)

    if args.cmd == "hub-host":
        out = run_hub_host(args.role, agent_cmd=args.agent_cmd, queue_dir=args.queue_dir, interval=args.interval,
                           timeout=args.timeout, once=args.once)
        print(json.dumps(out, ensure_ascii=False))
        return out.get("rc", 0) or (5 if out.get("alerts") else 0)

    if args.cmd == "survey":
        rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept, dropped = deduplicate_candidates(rows)
        md_lines = ["# 候选课题只读调研排序（0 训练 / 0 注册）", ""]
        for idx, r in enumerate(kept, 1):
            sc = batch.screen(r)
            print(json.dumps(sc, ensure_ascii=False))
            md_lines.append(
                f"{idx}. **`{sc['id']}`** (covered=`{sc['covered']}`, 缺项=`{sc['missing']}`, 预算上限=`{sc['cost']}`) | "
                f"损失: {sc['loss']} | 最强近邻: {sc['prior']} | 未解缺口: {sc['gap']} | 最便宜证伪: {sc['falsifier']}"
            )
        if dropped:
            md_lines.append("\n## 去重与墓碑淘汰项")
            for d in dropped:
                md_lines.append(f"- `{d['id']}`: {d['reason']}")
        if args.out_md:
            atomic_write_text(args.out_md, "\n".join(md_lines) + "\n")
        return 0

    if args.cmd == "audit-incoming":
        cards_md: list[str] = []
        for t in args.targets:
            for rec in extract_incoming_record(t):
                pf_errs = rec.get("_preflight_failures") or []
                reason_override = f"底层门禁未通过: {pf_errs[0]}" if pf_errs else None
                c = batch.card(rec, reason=reason_override)
                print(json.dumps(c, ensure_ascii=False))
                cards_md.append(render_result_card_md(c, rec))
        if args.out_md:
            atomic_write_text(args.out_md, "\n---\n\n".join(cards_md))
        return 0

    if args.cmd == "run-batch":
        ret = tuple(args.retire) if args.retire else None
        res = run_batch_orchestrator(
            args.input,
            state_dir=args.state,
            queue_dir=args.queue_dir,
            work_root=args.work_root,
            max_active=args.max_active,
            batch_budget_gpuh=args.batch_budget_gpuh,
            backend=args.backend,
            sim_spec_path=args.sim_spec,
            live_driver=args.live_driver,
            retire=ret,
            stop_after_ticks=args.stop_after_ticks,
            max_ticks=args.max_ticks,
            refill_below=args.refill_below,
            peer_pools=tuple(args.peer_pool),
            direction=args.direction,
        )
        summary_file = Path(res.get("summary_path", "")) if res.get("summary_path") else None
        if summary_file and summary_file.is_file():
            print(summary_file.read_text(encoding="utf-8"))
        else:
            print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.cmd == "write-selected":
        idea_list = [x.strip() for x in args.ideas.split(",") if x.strip()]
        res = write_selected_candidates(
            state_dir=args.state,
            idea_specs=idea_list,
            scope=args.scope,
            default_version=args.version,
            work_root=args.work_root,
            queue_dir=args.queue_dir,
            backend=args.backend,
            sim_spec_path=args.sim_spec,
            live_driver=args.live_driver,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
