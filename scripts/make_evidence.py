#!/usr/bin/env python3
"""回执与证据包的本地校验和生成（2026-12-18）。

12-17 Codex 一天 31 张 scope 卡全部 HOLD（30 张缺 `loss`），12-16 九张 v1 卡 HOLD，GPT-F 的 probe 回执缺
`duel_passed` 冻结在 NEEDS_RECONCILE——都是字段契约问题，不是科学否决，却各自烧掉一整轮立项。本工具让写回执的
一方当场按路由器自己的判据（research_batch.screen/ready/validate_probe）自查，并替方向线拼好送审证据包、算版本号。
它不放宽任何判据：用的就是路由器的同一套函数。

  python -X utf8 scripts/make_evidence.py check --scope <scope.json|brief+plan json> [--probe <json>] [--pilot <json>]
  python -X utf8 scripts/make_evidence.py build --id NV12-03 --out-dir <题目录>/review --scope <...> --probe <...> \
      --pilot <...> [--result <...>] [--topic "..."] [--measured-gpuh-topic NV12-03]

build 写 `<out-dir>/<版本前12位>/evidence.json`（有 --result 时写 evidence_result.json），打印完整版本号和
`--enqueue-review` 命令。probe 可直接给 run_two_stage_gate0 写出的 results/stage0_probe.json（取其 probe_receipt）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not (ROOT / "experiments").is_dir():  # deployed copy under offline-queue
    ROOT = HERE.parent / "auto-research"
if (HERE / "research_batch.py").is_file():
    # Deployed runtime prefers its co-deployed research_batch.py so repo/offline-queue never drift
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.append(str(ROOT / "scripts"))

import research_batch as rb  # noqa: E402

_REQUIRED_RB_ATTRS = ("BRIEF", "PLAN", "card", "diagnose_probe", "digest", "number", "present", "ready", "screen", "validate_g37")
_missing_rb = [name for name in _REQUIRED_RB_ATTRS if not hasattr(rb, name)]
if _missing_rb:
    raise RuntimeError(
        f"research_batch version mismatch ({getattr(rb, '__file__', '?')}): missing {', '.join(_missing_rb)}; "
        f"re-run deploy_offline_queue.py deploy so make_evidence.py and research_batch.py stay in sync"
    )

Q_DEFAULT = Path(r"C:\Users\33539\Desktop\auto\offline-queue")


def _load(p: str | None):
    if not p:
        return None
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def _scope_parts(obj) -> tuple[dict, dict]:
    """Accept a scope receipt ({key, brief, plan}), or {brief, plan}, or a bare brief."""
    if not isinstance(obj, dict):
        raise SystemExit("scope: expected a JSON object")
    brief = obj.get("brief") if isinstance(obj.get("brief"), dict) else (obj if "loss" in obj else {})
    plan = obj.get("plan") if isinstance(obj.get("plan"), dict) else {}
    return brief, plan


def _probe_part(obj) -> dict:
    if not isinstance(obj, dict):
        return {}
    if isinstance(obj.get("probe_receipt"), dict):  # run_two_stage_gate0 payload (results/stage0_probe.json)
        return obj["probe_receipt"]
    return obj["probe"] if isinstance(obj.get("probe"), dict) else obj


def _pilot_part(obj) -> dict:
    if not isinstance(obj, dict):
        return {}
    return obj["pilot"] if isinstance(obj.get("pilot"), dict) else obj


def _result_part(obj) -> dict:
    if not isinstance(obj, dict):
        return {}
    return obj["result"] if isinstance(obj.get("result"), dict) else obj


_G42_ML_VENUES = ("icml", "neurips", "iclr")
_G42_DIAGNOSTIC_TYPES = ("diagnostic", "benchmark", "analysis", "phenomenon", "empirical_phenomenon")
_G42_SYNTHETIC_ONLY = frozenset({"none", "synthetic_only", "self_made", "toy", "internal_only", "无", "自造"})
_G42_PEER_SIM_WARN_THRESHOLD = 0.15


def _g42_nonempty_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if rb.present(str(x)) and str(x).strip().lower() not in _G42_SYNTHETIC_ONLY]
    if isinstance(val, str) and rb.present(val) and val.strip().lower() not in _G42_SYNTHETIC_ONLY:
        parts = [p.strip() for p in val.replace("；", ";").split(";") if p.strip()]
        return [p for p in parts if rb.present(p) and p.lower() not in _G42_SYNTHETIC_ONLY]
    return []


def check_g42(brief: dict, plan: dict) -> list[str]:
    """G42: Anti-triviality (1+1=2), target-venue carrier alignment, and 0-GPU peer-similarity guard.

    Strictly backward-compatible with legacy scopes that omit G42 fields; fail-closed whenever
    claim_type, target_venue, or peer_mean_sim is declared. Does not trigger or replace P4/P5
    full simulated AI review (aligned with P1-01 and P1-04).
    """
    errs: list[str] = []
    if not isinstance(brief, dict):
        brief = {}
    if not isinstance(plan, dict):
        plan = {}

    # G42-A: Diagnostic / benchmark / phenomenon claims must name >=2 concrete published targets overturned
    #        and supply a 1-sentence anti-triviality pre-mortem.
    ctype = str(brief.get("claim_type") or "").strip().lower()
    if ctype and any(tok in ctype for tok in _G42_DIAGNOSTIC_TYPES):
        targets = _g42_nonempty_list(brief.get("overturned_targets"))
        if len(targets) < 2:
            errs.append(
                "[G42_NO_OVERTURNED_TARGET] 诊断/现象/基准类课题必须在 brief.overturned_targets 具名至少 2 条"
                "被直接推翻或修正的已发表论文(arXiv/顶会ID)或公开榜单结论（禁止自造沙箱重述教科书 1+1=2 常识）"
            )
        if not rb.present(brief.get("premortem_triviality")):
            errs.append(
                "[G42_MISSING_PREMORTEM] 诊断/现象/基准类课题必须填写 brief.premortem_triviality（一句 0-GPU 预验尸："
                "假设实验全按预期成功，为何不会被一句“教科书已知常识”拒稿）"
            )

    # G42-B: Pure ML venues (ICML/NeurIPS/ICLR non-Position) require real ML models and public benchmarks
    #        whenever declared (or explicitly disallow zero/synthetic-only carriers).
    venue_raw = str(
        plan.get("target_venue") or plan.get("venue")
        or brief.get("target_venue") or brief.get("venue")
        or ""
    ).strip().lower()
    is_ml_venue = any(v in venue_raw for v in _G42_ML_VENUES) and ("position" not in venue_raw)
    if is_ml_venue:
        if "ml_models" in plan or "ml_model_count" in plan:
            ml_list = _g42_nonempty_list(plan.get("ml_models"))
            ml_cnt = plan.get("ml_model_count")
            zero_ml = (rb.number(ml_cnt) and float(ml_cnt) <= 0) or ("ml_models" in plan and len(ml_list) == 0)
            if zero_ml:
                errs.append(
                    "[G42_VENUE_CARRIER_MISMATCH] 目标顶会为纯 ML 会议（ICML/NeurIPS/ICLR 非 Position），"
                    "但 plan.ml_models / ml_model_count 为空或 0；须纳入主流学习型模型对照，或改挂对口力学/机器人仿真出口"
                )
        if "public_benchmark" in plan or "public_benchmark_count" in plan:
            bm_list = _g42_nonempty_list(plan.get("public_benchmark"))
            bm_cnt = plan.get("public_benchmark_count")
            zero_bm = (rb.number(bm_cnt) and float(bm_cnt) <= 0) or ("public_benchmark" in plan and len(bm_list) == 0)
            if zero_bm:
                errs.append(
                    "[G42_VENUE_CARRIER_MISMATCH] 目标顶会为纯 ML 会议（ICML/NeurIPS/ICLR 非 Position），"
                    "但 plan.public_benchmark / public_benchmark_count 为空或纯自造合成沙箱；须接入公开基准或改挂对口出口"
                )

    # G42-C: 0-GPU search-peers low-similarity early warning (< 0.15 requires explicit justification).
    sim = brief.get("peer_mean_sim")
    if rb.number(sim) and float(sim) < _G42_PEER_SIM_WARN_THRESHOLD:
        if not rb.present(brief.get("peer_sim_justification")):
            errs.append(
                f"[G42_LOW_PEER_SIMILARITY] 立项 search-peers 均相似度 peer_mean_sim={float(sim):.3f} < "
                f"{_G42_PEER_SIM_WARN_THRESHOLD:.2f}（赛道载体疑似错配）；须补充 brief.peer_sim_justification 说明或调整目标会议"
            )
    return errs


def check(brief: dict, plan: dict, probe: dict | None, pilot: dict | None, result: dict | None,
          *, require_stages: tuple[str, ...] = (), repo_root: Path | None = None) -> list[str]:
    """Problems the router would turn into a HOLD/STOP card, in its own words. Empty list = passes the contract."""
    errs: list[str] = []
    view = rb.screen({"id": "CHECK", "brief": brief, "plan": plan})
    if view["missing"]:
        errs.append(f"[CONTRACT_MISSING] brief 缺字段或为空/未知: {', '.join(view['missing'])}（{', '.join(rb.BRIEF)} 必须是有内容的字符串）")
    if brief.get("covered") is not False:
        errs.append("[CONTRACT_MISSING] brief.covered 必须是布尔 false（已被覆盖则 true 并停止，不写 plan）")
    if brief.get("covered") is not True:
        if not plan:
            errs.append("[CONTRACT_MISSING] 缺 plan")
        elif not rb.ready(plan):
            miss = [k for k in rb.PLAN if not rb.present(plan.get(k))]
            nums = [k for k in ("target", "minimum", "cost_cap") if not rb.number(plan.get(k))]
            errs.append("[CONTRACT_MISSING] plan 不完整: " + ", ".join(
                ([f"缺/空 {'/'.join(miss)}"] if miss else []) + ([f"非数值 {'/'.join(nums)}"] if nums else [])
                + (["target<minimum 或 cost_cap<0"] if not miss and not nums else [])))
        if plan and not rb.present(plan.get("experiment")):
            errs.append("[CONTRACT_MISSING] plan.experiment 缺（experiments/<目录>）")
        errs.extend(check_g42(brief, plan))
    if "probe" in require_stages and probe is None:
        errs.append("[CONTRACT_MISSING] 缺 probe 阶段输入（初审/总控证据包必须包含 probe）")
    if "pilot" in require_stages and pilot is None:
        errs.append("[CONTRACT_MISSING] 缺 pilot 阶段输入（初审/总控证据包必须包含 pilot）")
    if "result" in require_stages and result is None:
        errs.append("[CONTRACT_MISSING] 缺 result 阶段输入（总控证据包必须包含 result）")

    if probe is not None:
        diag = rb.diagnose_probe(probe)
        if diag["status"] != "PASS":
            errs.append(f"[{diag['status']}] {diag['reason']}")
    if pilot is not None:
        if pilot.get("passed") is not True or not rb.present(pilot.get("source")):
            errs.append("[CONTRACT_MISSING] pilot 需要 passed=true 和 source（Tier-1 未过就止损）")
        spent, cap = pilot.get("cost"), plan.get("cost_cap")
        rem = pilot.get("confirm_cost_cap")
        if not (rb.number(spent) and rb.number(rem) and rb.number(cap) and 0 <= spent <= cap and 0 <= rem <= cap - spent):
            errs.append("[CONTRACT_MISSING] pilot.cost / confirm_cost_cap 与 plan.cost_cap 不自洽（需 0≤cost≤cap 且 0≤confirm_cost_cap≤cap−cost）")
        if plan.get("statistical") and not rb.validate_g37(pilot.get("g37"), strict_full=True):
            errs.append("[CONTRACT_MISSING] statistical 题的 pilot.g37 缺完整校准回执（G37）")
    if result is not None:
        for k in ("headline", "source", "worst"):
            if not rb.present(result.get(k)):
                errs.append(f"[CONTRACT_MISSING] result.{k} 缺（不可只交三字段）")
        if not rb.number(result.get("estimate")):
            errs.append("[CONTRACT_MISSING] result.estimate 需为数值（与 audit_manifest 同名 headline 一致）")
        ci = result.get("ci")
        if not (isinstance(ci, list) and len(ci) == 2 and all(rb.number(x) for x in ci) and float(ci[0]) <= float(ci[1])):
            errs.append("[CONTRACT_MISSING] result.ci 需为合法二元数值区间 [lo, hi] 且 lo <= hi")
        if type(result.get("guard_ok")) is not bool:
            errs.append("[CONTRACT_MISSING] result.guard_ok 必须是布尔值")
        if not (rb.number(result.get("cost")) and float(result["cost"]) >= 0):
            errs.append("[CONTRACT_MISSING] result.cost 需为非负数值")
        # Verify audit_manifest.json alignment when experiment directory exists
        exp_rel = plan.get("experiment") if isinstance(plan, dict) else ""
        if exp_rel and repo_root is not None:
            mp = (repo_root / exp_rel / "audit_manifest.json")
            if not mp.is_file():
                errs.append(f"[CONTRACT_MISSING] 缺 {exp_rel}/audit_manifest.json（总控确认必检）")
            else:
                try:
                    man = json.loads(mp.read_text(encoding="utf-8-sig"))
                    heads = [h for h in (man.get("headlines") or []) if isinstance(h, dict)]
                    match = next((h for h in heads if h.get("name") == result.get("headline") or h.get("metric") == result.get("headline")), None)
                    if heads and match is None:
                        errs.append(f"[CONTRACT_MISSING] result.headline={result.get('headline')} 未在 audit_manifest.json 中找到")
                except (OSError, ValueError) as exc:
                    errs.append(f"[CONTRACT_MISSING] audit_manifest.json 无法读取: {exc}")
    return errs


def cost_ledger(topic: str, qdir: Path, *, plan_version: str = "") -> dict:
    """P1-05: separate per-stage measured wall/queue cost from topic cumulative cost, deduplicated by remote_attempt.

    Never overwrites single-stage cost with whole-topic total, and never reports 0 when no matching records exist.
    """
    store = qdir / "gpu_tasks.json"
    if not store.is_file():
        return {"status": "unknown", "source": "no_queue_store", "topic_total_gpuh": None, "by_stage": {}, "attempts_counted": 0}
    try:
        d = json.loads(store.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"status": "unknown", "source": "corrupt_queue_store", "topic_total_gpuh": None, "by_stage": {}, "attempts_counted": 0}

    seen_remote: dict[str, dict] = {}
    by_stage: dict[str, dict] = {}
    matched = 0
    for t in d.get("tasks", []):
        if t.get("topic") != topic:
            continue
        if plan_version and (t.get("plan_version") or "") not in ("", plan_version):
            continue
        stage = str(t.get("stage") or "unknown")
        recs = t.get("attempt_records") or []
        if recs:
            for r in recs:
                matched += 1
                rkey = str(r.get("remote_attempt") or f"{t['id']}-a{r.get('attempt', 0)}")
                # Deduplicate resumes of the same remote attempt: take the union span [min(start), max(end)]
                cur = seen_remote.get(rkey)
                s_ts = float(r.get("started_at") or 0)
                e_ts = float(r.get("ended_at") or s_ts)
                q_s = float(r.get("queue_s") or 0)
                if cur is None:
                    seen_remote[rkey] = {"stage": stage, "start": s_ts, "end": e_ts, "queue_s": q_s,
                                         "wall_s": float(r.get("wall_s") or max(0.0, e_ts - s_ts))}
                else:
                    cur["start"] = min(cur["start"], s_ts) if cur["start"] and s_ts else (cur["start"] or s_ts)
                    cur["end"] = max(cur["end"], e_ts)
                    cur["wall_s"] = max(cur["wall_s"], max(0.0, cur["end"] - cur["start"]))
                    cur["queue_s"] = max(cur["queue_s"], q_s)
        elif t.get("started_at") and t.get("ended_at"):
            matched += 1
            rkey = f"{t['id']}-legacy"
            s_ts, e_ts = float(t["started_at"]), float(t["ended_at"])
            q_s = max(0.0, s_ts - float(t.get("created_at") or s_ts))
            seen_remote[rkey] = {"stage": stage, "start": s_ts, "end": e_ts, "queue_s": q_s,
                                 "wall_s": max(0.0, e_ts - s_ts)}

    if matched == 0:
        return {"status": "unknown", "source": "no_matching_tasks", "topic_total_gpuh": None, "by_stage": {}, "attempts_counted": 0}

    total_wall_s = 0.0
    total_queue_s = 0.0
    for item in seen_remote.values():
        st = item["stage"]
        bucket = by_stage.setdefault(st, {"wall_gpuh": 0.0, "queue_gpuh": 0.0, "attempts": 0, "cost_source": "queue_wall_clock"})
        bucket["wall_gpuh"] = round(bucket["wall_gpuh"] + item["wall_s"] / 3600.0, 4)
        bucket["queue_gpuh"] = round(bucket["queue_gpuh"] + item["queue_s"] / 3600.0, 4)
        bucket["attempts"] += 1
        total_wall_s += item["wall_s"]
        total_queue_s += item["queue_s"]

    return {
        "status": "measured",
        "source": "queue_wall_clock",
        "topic_total_gpuh": round(total_wall_s / 3600.0, 4),
        "topic_queue_gpuh": round(total_queue_s / 3600.0, 4),
        "by_stage": by_stage,
        "attempts_counted": len(seen_remote),
    }


def measured_gpuh(topic: str, qdir: Path, *, stage: str = "") -> float | None:
    """Backward-compatible helper: returns stage-scoped or topic-total GPUh, or None when unknown (never 0 on missing)."""
    led = cost_ledger(topic, qdir)
    if led["status"] != "measured":
        return None
    if stage:
        st_b = led["by_stage"].get(stage)
        return st_b["wall_gpuh"] if st_b else None
    return led["topic_total_gpuh"]


def render_views_from_scope(scope_obj: dict) -> dict:
    """P1-03: generate Idea Card (10 items), comparison row, and table_plan view from a single scope.json source."""
    brief, plan = _scope_parts(scope_obj)
    cid = str(scope_obj.get("id") or plan.get("experiment") or "CANDIDATE")
    scope_digest = rb.digest({"brief": brief, "plan": plan})
    g42_venue = plan.get("target_venue") or brief.get("target_venue") or ""
    g42_bm = plan.get("public_benchmark")
    g42_ml = plan.get("ml_models")
    g42_targets = _g42_nonempty_list(brief.get("overturned_targets"))
    g42_premortem = brief.get("premortem_triviality") or ""
    g42_sim = brief.get("peer_mean_sim")
    upstream_lineage = str(brief.get("upstream_lineage") or "").strip()
    independent_flaw = str(brief.get("independent_flaw_analysis") or "").strip()
    hero_concept = str(brief.get("hero_concept") or plan.get("hero_concept") or "").strip()
    ac_pitch = str(brief.get("ac_champion_pitch") or plan.get("ac_champion_pitch") or "").strip()
    decisive_figs = _g42_nonempty_list(plan.get("decisive_figures") or brief.get("decisive_figures"))
    carrier_extra = []
    if g42_venue:
        carrier_extra.append(f"目标会议：{g42_venue}")
    if g42_bm is not None:
        carrier_extra.append(f"公开基准：{g42_bm}")
    if g42_ml is not None:
        carrier_extra.append(f"ML 模型：{g42_ml}")
    carrier_suffix = ("；" + "；".join(carrier_extra)) if carrier_extra else ""
    target_suffix = f"；被推翻/修正靶子({len(g42_targets)})：{' / '.join(g42_targets[:4])}" if g42_targets else ""
    risk_extra = []
    if g42_premortem:
        risk_extra.append(f"0-GPU 反常识预验尸：{g42_premortem}")
    if rb.number(g42_sim):
        risk_extra.append(f"search-peers 均相似度：{float(g42_sim):.3f}")
    risk_suffix = ("；" + "；".join(risk_extra)) if risk_extra else ""
    lineage_suffix = f"；上游谱系与融合：{upstream_lineage}" if upstream_lineage else ""
    flaw_suffix = f"；独立实验/上游漏洞解剖：{independent_flaw}" if independent_flaw else ""
    card_lines = [f"# Idea 卡片 · {cid}（source_digest={scope_digest[:12]}）"]
    card_lines.extend([
        f"1. **核心科学问题**：{brief.get('science_question') or brief.get('loss') or '未填'}",
        f"2. **现有方法的局限（不盲信作者自述）**：{brief.get('loss') or '未填'}{flaw_suffix}",
        f"3. **已有研究、上游谱系与剩余缺口**：近邻：{brief.get('prior') or '未填'}{lineage_suffix}；缺口：{brief.get('gap') or '未填'}{target_suffix}",
        f"4. **核心机制**：{brief.get('mechanism') or brief.get('gap') or '未填'}",
        f"5. **推广能力与载体**：载体：{plan.get('experiment') or '未填'}；推广：{brief.get('transfer_scope') or plan.get('split') or '未填'}{carrier_suffix}",
        f"6. **最小判别实验**：强对照：{brief.get('baseline') or '未填'}；否决条件：{brief.get('falsifier') or plan.get('stop') or '未填'}",
        f"7. **完整实验可行性**：主轴 `{plan.get('axis') or '-'}`（目标 `{plan.get('target')}` / 底线 `{plan.get('minimum')}`），预算上限 `{plan.get('cost_cap')}` GPUh",
        f"8. **论文成文潜力与护栏**：护栏：{plan.get('guard') or '未填'}；收口：{plan.get('closure') or '证据足以支撑一篇完整论文即收口'}" + (f"；核心主图表：{' / '.join(decisive_figs[:4])}" if decisive_figs else ""),
        f"9. **最大拒稿风险**：{brief.get('top_risk') or brief.get('falsifier') or '待中期核查'}{risk_suffix}",
        f"10. **推荐结论**：{brief.get('recommendation') or ('淘汰（已覆盖）' if brief.get('covered') is True else '优先验证')}",
    ])
    if hero_concept or ac_pitch:
        card_lines.append(
            f"11. **后期成文包装（可选，收口阶段精炼）**：概念名 `{hero_concept or '待凝练'}`"
            + (f"；成文核心卖点：{ac_pitch}" if ac_pitch else "")
        )
    card_md = "\n".join(card_lines)
    row = {
        "id": cid,
        "source_digest": scope_digest,
        "upstream_lineage": upstream_lineage[:100],
        "independent_flaw": independent_flaw[:120],
        "problem": str(brief.get("science_question") or brief.get("loss") or "")[:80],
        "axis": str(plan.get("axis") or ""),
        "baseline": str(brief.get("baseline") or "")[:80],
        "cost_cap": plan.get("cost_cap"),
        "hero_concept": hero_concept[:80],
        "recommendation": str(brief.get("recommendation") or ("淘汰" if brief.get("covered") is True else "优先验证")),
    }
    return {"id": cid, "source_digest": scope_digest, "idea_card_md": card_md, "comparison_row": row}


def format_decision_line(card: dict, *, followup: dict | None = None) -> str:
    """P2-03: single decision-oriented summary line; drops followup when both outcomes lead to the same action."""
    support = f"{card.get('decision')} (est={card.get('estimate')}, ci={card.get('ci')}, axis={card.get('axis')})"
    counter = str(card.get("objection") or card.get("reason") or "未记录")
    nxt_part = "无补测（直接按当前结论执行）"
    branch_part = "维持当前结论"
    ft = followup or card.get("test")
    if isinstance(ft, dict):
        p_act = str(ft.get("if_pass") or "").strip()
        f_act = str(ft.get("if_fail") or "").strip()
        if p_act and f_act and p_act.lower() != f_act.lower():
            nxt_part = f"{ft.get('test', '-')} (cost_cap={ft.get('cost_cap', ft.get('cost', '?'))})"
            branch_part = f"过→{p_act} / 不过→{f_act}"
    return f"{support} | 最强反例: {counter} | 下一项及成本: {nxt_part} | 两分支行动: {branch_part}"


def _load_core_review(path_str: str | None) -> dict | None:
    """Load core-claim re-review status from either a review directory or a JSON summary file."""
    if not path_str:
        return None
    p = Path(path_str).resolve()
    if p.is_dir():
        try:
            try:
                from offline_queue import core_claim_review as ccr_mod
            except ImportError:
                import core_claim_review as ccr_mod  # type: ignore
            info = ccr_mod.inspect_core_review(p)
            info["required"] = True
            info["review_dir"] = str(p)
            return info
        except Exception as exc:
            return {"required": True, "status": f"inspect_error:{exc}", "review_dir": str(p)}
    obj = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(obj, dict):
        obj.setdefault("required", True)
        return obj
    return {"required": True, "status": "invalid_core_review_file"}


def decide_card(
    evidence: dict,
    checks: dict,
    *,
    advisory_evidence: list[dict] | None = None,
    core_claim_review: dict | None = None,
) -> dict:
    """P0-06: unified result-card decision reusing research_batch.card, keeping review PASS, card verdict and writing auth distinct."""
    ev_ver = rb.digest(evidence)
    if checks.get("evidence_version") and checks["evidence_version"] != ev_ver:
        return {
            "id": evidence.get("id", ""),
            "version": evidence.get("version", ""),
            "decision": "HOLD",
            "write_authorized": False,
            "reason": f"checks.json evidence_version 过期或不匹配（expected={ev_ver[:12]} got={str(checks.get('evidence_version'))[:12]}）",
        }
    row = dict(evidence)
    row["checks"] = checks
    if advisory_evidence:
        row["advisory_evidence"] = advisory_evidence
    if core_claim_review is not None:
        row["core_claim_review"] = core_claim_review
    card = rb.card(row)
    card["evidence_version"] = ev_ver
    card["write_authorized"] = False
    card["decision_line"] = format_decision_line(card)
    return card


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "build"):
        s = sp.add_parser(name)
        s.add_argument("--scope", required=True)
        s.add_argument("--probe")
        s.add_argument("--pilot")
        s.add_argument("--result")
        s.add_argument("--repo-root", default="", help="可选：校验 audit_manifest.json 用的仓库根目录")
        if name == "build":
            s.add_argument("--id", required=True)
            s.add_argument("--version-tag", default="v1", help="题目版本名（state 里的 v1/v2…）")
            s.add_argument("--out-dir", required=True, help="证据包父目录，如 experiments/<目录>/review")
            s.add_argument("--topic", default="")
            s.add_argument("--lane", default="", help="提交线名，填入建议的 --enqueue-review 命令")
            s.add_argument("--measured-gpuh-topic", default="", help="按任务队列实测生成成本分账的题号")
            s.add_argument("--queue-dir", default=str(Q_DEFAULT))
            s.add_argument("--advisory", action="append", default=[], help="附加参考证据路径（如 GPT reply.json，不替代 checks.json）")
            s.add_argument("--core-review", default="", help="可选：核心贡献变化专项重审目录或状态 JSON（独立于 P4/P5 模拟审稿与正式票据）")
    dec = sp.add_parser("decide", help="复用 research_batch.card 统一产出结果卡结论（不授权写稿）")
    dec.add_argument("--evidence", required=True)
    dec.add_argument("--checks", required=True)
    dec.add_argument("--advisory", action="append", default=[])
    dec.add_argument("--core-review", default="", help="可选：核心贡献变化专项重审目录或状态 JSON（未通过时阻断旧结论带入与推荐写作）")
    rv = sp.add_parser("render-views", help="P1-03: 从单一事实源 scope.json 生成 10 项 Idea 卡片与横向比较行")
    rv.add_argument("--scope", required=True)
    rv.add_argument("--out-card", default="")
    a = ap.parse_args(argv)

    if a.cmd == "render-views":
        views = render_views_from_scope(_load(a.scope))
        if a.out_card:
            Path(a.out_card).write_text(views["idea_card_md"] + "\n", encoding="utf-8")
        print(json.dumps(views, ensure_ascii=False, indent=2))
        return 0

    if a.cmd == "decide":
        ev = _load(a.evidence)
        ch = _load(a.checks)
        adv = [{"path": p, "role": "advisory"} for p in a.advisory]
        ccr = _load_core_review(a.core_review) if a.core_review else None
        card = decide_card(ev, ch, advisory_evidence=adv, core_claim_review=ccr)
        print(json.dumps(card, ensure_ascii=False, indent=2))
        return 0 if card.get("decision") in ("WRITE_CANDIDATE", "ONE_TEST", "HOLD", "STOP") else 1

    brief, plan = _scope_parts(_load(a.scope))
    probe = _probe_part(_load(a.probe)) if a.probe else None
    pilot = _pilot_part(_load(a.pilot)) if a.pilot else None
    result = _result_part(_load(a.result)) if a.result else None

    cost_breakdown = None
    if a.cmd == "build" and a.measured_gpuh_topic:
        cost_breakdown = cost_ledger(a.measured_gpuh_topic, Path(a.queue_dir))
        # P1-05: backfill only stage-specific probe cost if missing, NEVER overwrite with whole-topic cumulative total.
        if probe is not None and cost_breakdown["status"] == "measured":
            st_probe = cost_breakdown["by_stage"].get("probe")
            if st_probe is not None and not rb.number(probe.get("cost")):
                print(f"COST_BACKFILL probe.cost None -> {st_probe['wall_gpuh']} GPUh（probe 阶段队列实测）")
                probe = dict(probe, cost=st_probe["wall_gpuh"], cost_source=st_probe["cost_source"])

    req_stages: tuple[str, ...] = ()
    if a.cmd == "build":
        req_stages = ("probe", "pilot", "result") if result is not None else ("probe", "pilot")
    repo_root = Path(a.repo_root).resolve() if a.repo_root else None
    errs = check(brief, plan, probe, pilot, result, require_stages=req_stages, repo_root=repo_root)
    if errs:
        print("CONTRACT_FAIL（按状态区分契约缺失 / 基础设施异常 / 有效实验负结果）:")
        for e in errs:
            print(f"  - {e}")
        return 1
    if a.cmd == "check":
        print("CONTRACT_OK")
        return 0

    ev = {"id": a.id, "version": a.version_tag, "brief": brief, "plan": plan, "probe": probe or {}, "pilot": pilot or {}}
    if a.topic:
        ev["topic"] = a.topic
    if cost_breakdown is not None:
        ev["cost_ledger"] = cost_breakdown
    if a.advisory:
        ev["advisory_evidence"] = [{"path": p, "role": "advisory"} for p in a.advisory]
    if a.core_review:
        ev["core_claim_review"] = _load_core_review(a.core_review)
    name = "evidence.json"
    if result is not None:
        ev["result"] = result
        name = "evidence_result.json"
    ver = rb.digest(ev)
    out = Path(a.out_dir).resolve() / ver[:12]
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    if path.exists() and rb.digest(json.loads(path.read_text(encoding="utf-8"))) != ver:
        print(f"REFUSED: {path} 已存在且内容不同（证据变了就换新版本）")
        return 2
    path.write_text(json.dumps(ev, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    role = "controller" if result is not None else "auditor"
    lane_flag = f" --lane {a.lane}" if a.lane else ""
    print(f"EVIDENCE_OK {path}\nversion={ver}")
    print("enqueue（在设了 AUTO_RESEARCH_MODE=explore 的命令里运行）:")
    print(f"  python -X utf8 {Q_DEFAULT / 'wait_job_done.py'} --enqueue-review {a.id} --role {role} "
          f"--evidence-version {ver} --dir \"{out}\" --note {name}{lane_flag} --cid <本对话ID>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
