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
                "title": str(item.get("title") or ""),
                "summary": str(item.get("one_line_verdict") or item.get("notes") or "")[:200],
            })
    return out


def deduplicate_candidates(rows: list[dict[str, Any]], repo_root: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate by ID, de-jargoned mechanism fingerprint, and exact L0 tombstone ID collision."""
    tombstones = {t["id"].upper(): t for t in load_l0_tombstones(repo_root)}
    seen_ids: set[str] = set()
    seen_sigs: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for row in rows:
        iid = str(row.get("id") or "").strip().upper()
        if not iid:
            dropped.append({"id": "?", "reason": "missing_id"})
            continue
        row = dict(row, id=iid, version=str(row.get("version") or "v1").strip())
        if iid in seen_ids:
            dropped.append({"id": iid, "reason": f"duplicate_id:{iid}"})
            continue
        if iid in tombstones and not row.get("allow_reopen"):
            dropped.append({"id": iid, "reason": f"l0_tombstone_collision:{tombstones[iid]['title'][:80]}"})
            continue
        sig = _de_jargon_signature(row)
        has_substance = bool(row.get("topic") or row.get("brief"))
        if has_substance and sig in seen_sigs:
            dropped.append({"id": iid, "reason": f"duplicate_mechanism_of:{seen_sigs[sig]}"})
            continue
        seen_ids.add(iid)
        if has_substance:
            seen_sigs[sig] = iid
        kept.append(row)
    kept.sort(key=batch.rank_key)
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

    write_cands.sort(key=lambda c: (-(c.get("ci", [0, 0])[0] if isinstance(c.get("ci"), list) and len(c["ci"]) == 2 else -1e9), c.get("actual_cost", 1e9)))
    one_tests.sort(key=lambda c: float((c.get("test") or {}).get("cost_cap", 1e9)))

    out = ["# 批次探索与审核一屏汇总", ""]
    out.append("## 1. 最值得写的候选（`WRITE_CANDIDATE` · 默认未启动写作）")
    if write_cands:
        for c in write_cands:
            out.append(
                f"- **`{c['id']}@{c.get('version','v1')}`** | 实测 `{c.get('estimate')} {c.get('unit','')}` "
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
        real_receipt = _build_sim_stage_artifacts_and_receipt(action, item, spec, work_root)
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
            "scope": action,
            "idea_id": iid,
            "version": item["version"],
            "artifact": str(out_md.relative_to(work_root)).replace("\\", "/"),
            "full_p_accept_evaluated": False,
        }

    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        raise RuntimeError("explore stage executed without AUTO_RESEARCH_MODE=explore")
    return _build_sim_stage_artifacts_and_receipt(action, item, spec, work_root)


def _build_sim_stage_artifacts_and_receipt(action: str, item: dict[str, Any], spec: dict[str, Any], work_root: Path) -> dict[str, Any]:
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
        pf_log = exp_dir / "results" / "preflight_plan.log"
        with _patch_attr(ap, "ROOT", work_root):
            rep = ap.audit_dir(exp_dir, strict=True)
        pf_ok = len(rep.errors) == 0
        atomic_write_text(pf_log, json.dumps({"errors": rep.errors, "warns": rep.warns}, ensure_ascii=False))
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
            "preflight_ok": pf_ok,
            "preflight_log": f"{exp_rel}/results/preflight_plan.log",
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

    # Built-in deterministic live stage harvesting when the experiment directory already has stage receipts/artifacts
    action = payload["action"]
    item = payload["item"]
    exp_rel = (item.get("plan") or {}).get("experiment")
    if exp_rel:
        cand_receipt = (args.work_root / exp_rel / "batch_receipts" / f"{action}.json")
        if cand_receipt.is_file():
            sys.stdout.write(cand_receipt.read_text(encoding="utf-8"))
            return 0
    sys.stderr.write(f"PENDING_AGENT_STAGE action={action} id={item.get('id')}: provide stage receipt or --live-driver\n")
    return 75  # EX_TEMPFAIL: keep waiting for active exploration agent without marking permanent crash


# ---------------------------------------------------------------------------
# Batch Orchestrator & Request Consumer (`run-batch`)
# ---------------------------------------------------------------------------
def _read_hub_uuid(queue_dir: Path, role: str) -> str:
    fname = "early_auditor_id.txt" if role == "auditor" else "lead_controller_id.txt"
    for base in (queue_dir, Path(r"C:\Users\33539\Desktop\auto\offline-queue")):
        p = base / fname
        if p.is_file():
            val = p.read_text(encoding="utf-8", errors="ignore").strip()
            if val:
                return val
    return "UNREGISTERED_HUB"


def run_batch_orchestrator(
    input_jsonl: Path,
    *,
    state_dir: Path,
    queue_dir: Path | None = None,
    work_root: Path | None = None,
    max_active: int = 4,
    batch_budget_gpuh: float = 48.0,
    backend: str = "live",
    sim_spec_path: Path | None = None,
    live_driver: Path | None = None,
    retire: tuple[str, str] | None = None,
    stop_after_ticks: int = 0,
    max_ticks: int = 80,
) -> dict[str, Any]:
    wroot = (work_root or ROOT).resolve()
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    qdir = queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve()
    qdir.mkdir(parents=True, exist_ok=True)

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

    ledger_path = state_dir / "batch_ledger.json"
    if ledger_path.is_file():
        bledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        bledger = {
            "active_ids": [],
            "completed_ids": [],
            "isolated_errors": [],
            "dispatch_counts": {},
            "paid_dispatches": {},
            "stage_entered": {},
            "stage_completed": {},
            "recovered_from_disk": 0,
            "stale_reviews_blocked": 0,
            "unauthorized_writes": 0,
            "duplicate_paid_dispatches": 0,
            "late_review_tests_fired": [],
        }

    row_by_id = {r["id"]: r for r in pool}
    remaining_ids = [
        r["id"] for r in pool
        if r["id"] not in bledger["completed_ids"]
        and r["id"] not in {e["id"] for e in bledger["isolated_errors"]}
        and r["id"] not in bledger["active_ids"]
    ]

    child_env_base = os.environ.copy()
    child_env_base["AUTO_RESEARCH_QUEUE_DIR"] = str(qdir)

    cfg = SimpleNamespace(
        mode="explore",
        state=state_dir,
        authorize=[],
        worker=None,
        scope=None,
        timeout=300,
    )

    ticks = 0
    with _patch_attr(batch, "ROOT", wroot), _patch_attr(ap, "ROOT", wroot), \
            _patch_attr(queue, "STATE_DIR", qdir), \
            _patch_attr(queue, "REVIEW_QUEUE_FILE", qdir / "review_queue.json"), \
            _patch_attr(queue, "NV_LANES_FILE", qdir / "nv_lanes.json"):

        while ticks < max_ticks:
            ticks += 1
            progress_made = False

            # 0) Reconcile any interrupted claims BEFORE routing (promotes already-landed disk artifacts with 0 redispatch!)
            for aid in list(bledger["active_ids"]):
                row = row_by_id.get(aid)
                if not row:
                    continue
                fdir = state_dir / aid / row["version"]
                for stage in batch.FIELDS:
                    rec_p = fdir / f"{stage}.json"
                    claim_p = fdir / f"{stage}.claim.json"
                    sent_p = fdir / f"{stage}.sent"
                    staged_p = fdir / f"{stage}.staged_receipt.json"
                    if rec_p.is_file() or not (claim_p.is_file() or sent_p.is_file()):
                        continue
                    with queue._state_lock(fdir / f"{stage}.claim"):
                        if rec_p.is_file():
                            continue
                        if staged_p.is_file():
                            staged_data = json.loads(staged_p.read_text(encoding="utf-8"))
                            atomic_write_json(rec_p, staged_data)
                            staged_p.unlink(missing_ok=True)
                            atomic_write_json(claim_p, {
                                "key": sent_p.read_text(encoding="utf-8").strip() if sent_p.is_file() else "",
                                "stage": stage,
                                "status": "RECOVERED_FROM_DISK",
                                "exit_code": 0,
                            })
                            bledger["recovered_from_disk"] += 1
                            bledger["stage_completed"][stage] = bledger["stage_completed"].get(stage, 0) + 1
                            progress_made = True
                            continue
                        claim_info = json.loads(claim_p.read_text(encoding="utf-8")) if claim_p.is_file() else {}
                        if claim_info.get("status") == "TEMP_WAITING_AGENT":
                            continue
                        bledger["active_ids"].remove(aid)
                        bledger["isolated_errors"].append({
                            "id": aid,
                            "version": row["version"],
                            "stage": stage,
                            "key": claim_info.get("key", ""),
                            "error": f"EXECUTOR_FAILED_NO_RECEIPT (exit={claim_info.get('exit_code','?')}); blocked duplicate dispatch",
                        })
                        progress_made = True
                        break

            # 1) Backfill active slots (items waiting on external review do NOT occupy local compute slots!)
            waiting_on_review: set[str] = set()
            for aid in list(bledger["active_ids"]):
                r = row_by_id.get(aid)
                if not r:
                    continue
                fdir = state_dir / aid / r["version"]
                if (fdir / "evidence.json").is_file() and not (fdir / "result.request.json").is_file() and not (fdir / "card.json").is_file():
                    waiting_on_review.add(aid)

            spent_gpuh = _compute_spent_gpuh(state_dir, row_by_id)
            compute_busy = len([x for x in bledger["active_ids"] if x not in waiting_on_review])
            while remaining_ids and compute_busy < max_active and spent_gpuh < batch_budget_gpuh:
                nxt = remaining_ids.pop(0)
                bledger["active_ids"].append(nxt)
                compute_busy += 1
                progress_made = True

            # 2) Route every active item via research_batch.route (non-blocking)
            latest_events: dict[str, dict[str, Any]] = {}
            for aid in list(bledger["active_ids"]):
                row = row_by_id[aid]
                # Only pass id/version/topic (+ pre-explore brief/plan if given) to explore router
                explore_in = {k: row[k] for k in ("id", "version", "topic", "brief", "plan") if k in row}
                try:
                    ev = batch.route(explore_in, cfg)
                    latest_events[aid] = ev
                except Exception as exc:
                    bledger["active_ids"].remove(aid)
                    bledger["isolated_errors"].append({"id": aid, "version": row["version"], "error": str(exc)})
                    progress_made = True
                    continue

                if "decision" in ev:
                    fdir = state_dir / aid / row["version"]
                    w_obj = json.loads((fdir / "work.json").read_text(encoding="utf-8")) if (fdir / "work.json").is_file() else {}
                    atomic_write_text(fdir / "RESULT_CARD.md", render_result_card_md(ev, w_obj))
                    bledger["active_ids"].remove(aid)
                    if aid not in bledger["completed_ids"]:
                        bledger["completed_ids"].append(aid)
                    if retire:
                        rc_ret = subprocess.run(
                            [
                                sys.executable, "-X", "utf8",
                                str(ROOT / "scripts" / "offline_queue" / "wait_job_done.py"),
                                "--retire-lane", retire[0], "--cid", retire[1],
                            ],
                            env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                            capture_output=True, text=True, encoding="utf-8",
                        ).returncode
                        if rc_ret != 0:
                            raise RuntimeError(f"retire lane failed rc={rc_ret}")
                    progress_made = True

            # 3) Consume stage requests (`<stage>.request.json`) with claim + crash reconciliation
            for aid in list(bledger["active_ids"]):
                row = row_by_id[aid]
                fdir = state_dir / aid / row["version"]
                for stage in batch.FIELDS:
                    req_p = fdir / f"{stage}.request.json"
                    rec_p = fdir / f"{stage}.json"
                    if not req_p.is_file() or rec_p.is_file():
                        continue
                    req_obj = json.loads(req_p.read_text(encoding="utf-8"))
                    key = req_obj["key"]
                    claim_p = fdir / f"{stage}.claim.json"
                    sent_p = fdir / f"{stage}.sent"
                    staged_p = fdir / f"{stage}.staged_receipt.json"

                    with queue._state_lock(fdir / f"{stage}.claim"):
                        if rec_p.is_file():
                            continue
                        if claim_p.is_file() or sent_p.is_file():
                            # Crash / restart reconciliation path: NEVER duplicate-dispatch paid work!
                            if staged_p.is_file():
                                staged_data = json.loads(staged_p.read_text(encoding="utf-8"))
                                atomic_write_json(rec_p, staged_data)
                                staged_p.unlink(missing_ok=True)
                                bledger["recovered_from_disk"] += 1
                                bledger["stage_completed"][stage] = bledger["stage_completed"].get(stage, 0) + 1
                                progress_made = True
                                continue
                            claim_info = json.loads(claim_p.read_text(encoding="utf-8")) if claim_p.is_file() else {}
                            if claim_info.get("status") == "TEMP_WAITING_AGENT":
                                continue
                            bledger["active_ids"].remove(aid)
                            bledger["isolated_errors"].append({
                                "id": aid,
                                "version": row["version"],
                                "stage": stage,
                                "key": key,
                                "error": f"EXECUTOR_FAILED_NO_RECEIPT (exit={claim_info.get('exit_code','?')}); blocked duplicate dispatch",
                            })
                            progress_made = True
                            break

                        # First-time claim
                        bledger["stage_entered"][stage] = bledger["stage_entered"].get(stage, 0) + 1
                        prev_cnt = bledger["dispatch_counts"].get(key, 0)
                        bledger["dispatch_counts"][key] = prev_cnt + 1
                        if stage in PAID_STAGES:
                            prev_paid = bledger["paid_dispatches"].get(key, 0)
                            if prev_paid >= 1:
                                bledger["duplicate_paid_dispatches"] += 1
                            bledger["paid_dispatches"][key] = prev_paid + 1

                        atomic_write_json(claim_p, {
                            "key": key,
                            "stage": stage,
                            "claimed_by_pid": os.getpid(),
                            "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "status": "RUNNING",
                        })
                        atomic_write_text(sent_p, key)

                    # Execute stage worker subprocess with isolated AUTO_RESEARCH_MODE=explore
                    worker_cmd = [
                        sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                        "_worker", "--backend", backend, "--work-root", str(wroot),
                    ]
                    if sim_spec_path:
                        worker_cmd += ["--sim-spec", str(sim_spec_path)]
                    if live_driver:
                        worker_cmd += ["--live-driver", str(live_driver)]
                    worker_input = dict(req_obj, staged_receipt_path=str(staged_p))
                    proc = subprocess.run(
                        worker_cmd,
                        input=json.dumps(worker_input, ensure_ascii=False),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                    )
                    if proc.returncode == 0:
                        receipt_obj = json.loads(proc.stdout)
                        atomic_write_json(rec_p, receipt_obj)
                        atomic_write_json(claim_p, {
                            "key": key, "stage": stage, "status": "DONE", "exit_code": 0,
                        })
                        bledger["stage_completed"][stage] = bledger["stage_completed"].get(stage, 0) + 1
                        progress_made = True
                    elif proc.returncode == 75:
                        # Waiting for interactive agent in live mode; clear sent/claim to TEMP_WAITING_AGENT
                        sent_p.unlink(missing_ok=True)
                        claim_p.unlink(missing_ok=True)
                    else:
                        atomic_write_json(claim_p, {
                            "key": key,
                            "stage": stage,
                            "status": "FAILED",
                            "exit_code": proc.returncode,
                            "stderr": (proc.stderr or "")[:400],
                        })
                        progress_made = True
                        if proc.returncode == 99 and stop_after_ticks:
                            # Simulated process crash mid-batch before reconciliation!
                            atomic_write_json(ledger_path, bledger)
                            return {"status": "SIMULATED_PROCESS_CRASH", "ticks": ticks, "ledger": bledger}

            # 4) Dual-channel versioned review outbox & simulated/callback review resolution
            rq_file = qdir / "review_queue.json"
            if rq_file.is_file():
                rq_data = queue._read_reviews(rq_file)
                outbox_dir = state_dir / "review_outbox"
                for item_q in rq_data["items"]:
                    if item_q["status"] != "PENDING":
                        continue
                    iid_q = item_q["idea_id"]
                    role_q = item_q["role"]
                    ver_q = item_q["version"]
                    hub_uid = _read_hub_uuid(qdir, role_q)
                    out_ticket = outbox_dir / f"{role_q}_{iid_q}_{ver_q[:16]}.json"
                    if not out_ticket.is_file():
                        atomic_write_json(out_ticket, {
                            "idea_id": iid_q,
                            "role": role_q,
                            "evidence_version": ver_q,
                            "target_hub_cid": hub_uid,
                            "sanitized_evidence_path": str(Path(item_q.get("exp_dir", "")) / item_q.get("note", "evidence.json")),
                            "dispatched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        })
                        bledger["stage_entered"][role_q] = bledger["stage_entered"].get(role_q, 0) + 1

                    if backend == "sim":
                        idea_spec = sim_spec.get("ideas", {}).get(iid_q, {})
                        # Optional test: inject a stale old-version PASS before resolving current version!
                        stale_ver = idea_spec.get("inject_stale_pass_version")
                        stale_tag = f"{iid_q}:{role_q}:{stale_ver}"
                        if stale_ver and stale_tag not in bledger["late_review_tests_fired"]:
                            bledger["late_review_tests_fired"].append(stale_tag)
                            stale_proc = subprocess.run(
                                [
                                    sys.executable, "-X", "utf8",
                                    str(ROOT / "scripts" / "offline_queue" / "wait_job_done.py"),
                                    "--resolve-review", iid_q,
                                    "--role", role_q,
                                    "--evidence-version", str(stale_ver),
                                    "--verdict", "PASS",
                                    "--note", "late_old_version_reply",
                                ],
                                env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                                capture_output=True, text=True, encoding="utf-8",
                            )
                            if stale_proc.returncode == 3:
                                bledger["stale_reviews_blocked"] += 1

                        verdict_map = idea_spec.get("review_verdicts", {})
                        verdict_val = str(verdict_map.get(role_q, "PASS"))
                        if verdict_val != "WAIT":
                            res_proc = subprocess.run(
                                [
                                    sys.executable, "-X", "utf8",
                                    str(ROOT / "scripts" / "offline_queue" / "wait_job_done.py"),
                                    "--resolve-review", iid_q,
                                    "--role", role_q,
                                    "--evidence-version", ver_q,
                                    "--verdict", verdict_val,
                                    "--note", f"verified_{role_q}_{ver_q[:12]}",
                                ],
                                env={**child_env_base, "AUTO_RESEARCH_MODE": "explore"},
                                capture_output=True, text=True, encoding="utf-8",
                            )
                            if res_proc.returncode == 0:
                                bledger["stage_completed"][role_q] = bledger["stage_completed"].get(role_q, 0) + 1
                                progress_made = True

            atomic_write_json(ledger_path, bledger)
            if stop_after_ticks and ticks >= stop_after_ticks:
                break
            if not bledger["active_ids"] and not remaining_ids:
                break
            if not progress_made:
                break

    # Build final 1-screen summary
    cards: list[dict[str, Any]] = []
    for cid in bledger["completed_ids"]:
        r = row_by_id.get(cid)
        ver = r["version"] if r else "v1"
        cp = state_dir / cid / ver / "card.json"
        if cp.is_file():
            cards.append(json.loads(cp.read_text(encoding="utf-8")))

    waiting_list = [{"id": aid, "version": row_by_id[aid]["version"]} for aid in bledger["active_ids"] if aid in row_by_id]
    summary_md = render_batch_summary_md(
        cards,
        waiting_items=waiting_list,
        isolated_errors=bledger["isolated_errors"],
        dropped=dropped,
        metrics=bledger,
    )
    atomic_write_text(state_dir / "BATCH_SUMMARY.md", summary_md)
    return {
        "status": "COMPLETED" if not waiting_list else "PARTIAL_WAITING",
        "ticks": ticks,
        "cards": cards,
        "dropped": dropped,
        "waiting": waiting_list,
        "isolated_errors": bledger["isolated_errors"],
        "ledger": bledger,
        "summary_path": str(state_dir / "BATCH_SUMMARY.md"),
    }


def _compute_spent_gpuh(state_dir: Path, row_by_id: dict[str, dict[str, Any]]) -> float:
    total = 0.0
    for iid, row in row_by_id.items():
        wp = state_dir / iid / row["version"] / "work.json"
        if not wp.is_file():
            continue
        try:
            w = json.loads(wp.read_text(encoding="utf-8"))
            if isinstance(w.get("result"), dict) and isinstance(w["result"].get("cost"), (int, float)):
                total += float(w["result"]["cost"])
            elif isinstance(w.get("pilot"), dict) and isinstance(w["pilot"].get("cost"), (int, float)):
                total += float(w["pilot"]["cost"])
        except Exception:
            pass
    return total


# ---------------------------------------------------------------------------
# Explicit Multi-Idea Write Delegation without Manual Token Pasting (`write-selected`)
# ---------------------------------------------------------------------------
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
            atomic_write_json(rec_p, receipt_obj)
            delivered.append({"id": srow["id"], "version": srow["version"], "action": "DELIVERED", "scope": scope, "receipt": receipt_obj})

    return {"grants": grant_records, "delivered": delivered}


def emit_next_actions(state_dir: Path, queue_dir: Path | None = None) -> dict[str, Any]:
    """Emit self-contained per-idea subagent briefs (`Model="inherit"`, TypeName="self") to prevent O(N^2) single-window bloat."""
    state_dir = state_dir.resolve()
    qdir = (queue_dir.resolve() if queue_dir else queue.STATE_DIR.resolve())
    briefs_dir = state_dir / "subagent_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    actions: list[dict[str, Any]] = []

    if state_dir.is_dir():
        for idir in sorted(state_dir.iterdir()):
            if not idir.is_dir() or idir.name in ("review_outbox", "subagent_briefs"):
                continue
            for vdir in sorted(idir.iterdir()):
                if not vdir.is_dir() or (vdir / "card.json").is_file():
                    continue
                for stage in (*batch.FIELDS, "outline", "draft", "revise"):
                    req_p = vdir / f"{stage}.request.json"
                    rec_p = vdir / f"{stage}.json"
                    if not req_p.is_file() or rec_p.is_file():
                        continue
                    req_obj = json.loads(req_p.read_text(encoding="utf-8"))
                    iid = idir.name
                    ver = vdir.name
                    mode_req = "write" if stage in ("outline", "draft", "revise") else "explore"
                    brief_md = briefs_dir / f"{iid}_{ver}_{stage}.md"
                    prompt_txt = (
                        f"# 单题隔离执行简报 · {iid}@{ver} [{stage}]\n"
                        f"- 派发方式：`invoke_subagent(TypeName=\"self\", Model=\"inherit\", Role=\"{iid} {stage} Executor\", Prompt=<本简报>)`（严禁降级模型）\n"
                        f"- 请求文件：`{req_p}`（幂等 key=`{req_obj.get('key')}`）\n"
                        f"- 交付目标：完成后以无 BOM UTF-8 原子写入回执 `{rec_p}` 并立即退出释放子代理上下文\n"
                        f"- 省 Token 三件套：\n"
                        f"  1) 查函数签名跑 `python -X utf8 experiments/common/tier1_harness.py --api`（禁整读 >30KB 工具源码）；\n"
                        f"  2) Gate-0 探针直接复用 `experiments/common/stage0_3d_runners.py`（仅写 50-100 行核心机制）；\n"
                        f"  3) 远端上卡收果单命令跑 `AUTO_RESEARCH_MODE={mode_req} python -X utf8 C:\\Users\\33539\\Desktop\\auto\\offline-queue\\run_remote_experiment.py ...`。\n"
                    )
                    atomic_write_text(brief_md, prompt_txt)
                    actions.append({
                        "type": "SUBAGENT_STAGE",
                        "id": iid,
                        "version": ver,
                        "stage": stage,
                        "subagent": {"TypeName": "self", "Model": "inherit", "Role": f"{iid} {stage} Executor"},
                        "request_path": str(req_p),
                        "receipt_path": str(rec_p),
                        "brief_path": str(brief_md),
                    })

    rq_p = qdir / "review_queue.json"
    if rq_p.is_file():
        for item in queue._read_reviews(rq_p)["items"]:
            if item["status"] == "PENDING":
                actions.append({
                    "type": "PENDING_DUAL_REVIEW",
                    "id": item["idea_id"],
                    "role": item["role"],
                    "evidence_version": item["version"],
                    "target_hub_cid": _read_hub_uuid(qdir, item["role"]),
                })
    return {"count": len(actions), "actions": actions}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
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
    pr.add_argument("--max-active", type=int, default=4)
    pr.add_argument("--batch-budget-gpuh", type=float, default=48.0)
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

    pn = sub.add_parser("next-actions", help="导出当前待执行阶段的单题隔离 self 子代理简报（Model=inherit，防单窗多题上下文滚雪球）")
    pn.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    pn.add_argument("--queue-dir", type=Path)

    args = p.parse_args(raw_argv)

    if args.cmd == "next-actions":
        print(json.dumps(emit_next_actions(args.state, args.queue_dir), ensure_ascii=False, indent=2))
        return 0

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
