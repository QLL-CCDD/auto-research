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

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "research_batch.py").is_file():  # deployed copy under offline-queue
    ROOT = Path(__file__).resolve().parent.parent / "auto-research"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import research_batch as rb  # noqa: E402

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


def check(brief: dict, plan: dict, probe: dict | None, pilot: dict | None, result: dict | None) -> list[str]:
    """Problems the router would turn into a HOLD/STOP card, in its own words. Empty list = passes the contract."""
    errs: list[str] = []
    view = rb.screen({"id": "CHECK", "brief": brief, "plan": plan})
    if view["missing"]:
        errs.append(f"brief 缺字段或为空/未知: {', '.join(view['missing'])}（{', '.join(rb.BRIEF)} 必须是有内容的字符串）")
    if brief.get("covered") is not False:
        errs.append("brief.covered 必须是布尔 false（已被覆盖则 true 并停止，不写 plan）")
    if brief.get("covered") is not True:
        if not plan:
            errs.append("缺 plan")
        elif not rb.ready(plan):
            miss = [k for k in rb.PLAN if not rb.present(plan.get(k))]
            nums = [k for k in ("target", "minimum", "cost_cap") if not rb.number(plan.get(k))]
            errs.append("plan 不完整: " + ", ".join(
                ([f"缺/空 {'/'.join(miss)}"] if miss else []) + ([f"非数值 {'/'.join(nums)}"] if nums else [])
                + (["target<minimum 或 cost_cap<0"] if not miss and not nums else [])))
        if plan and not rb.present(plan.get("experiment")):
            errs.append("plan.experiment 缺（experiments/<目录>）")
    if probe is not None:
        if not probe:
            errs.append("probe 为空")
        else:
            if not rb.present(probe.get("source")) or type(probe.get("duel_passed")) is not bool:
                errs.append("probe 需要 duel_passed（布尔）和 source（结果文件路径）")
            if not isinstance(probe.get("inputs"), dict):
                errs.append("probe.inputs 缺（oracle_or_nominal_sr / baseline_srs / probe_seeds / tier1_holdout_seeds / "
                            "probe_state_ids / holdout_state_ids）")
            else:
                try:
                    if not rb.validate_probe(probe):
                        errs.append("probe 未过 Gate-0 或双净胜（这是科学结论：止损，不是补字段）")
                except (KeyError, TypeError, ValueError, AssertionError) as exc:
                    errs.append(f"probe 校验报错: {type(exc).__name__}: {str(exc)[:160]}")
    if pilot is not None:
        if pilot.get("passed") is not True or not rb.present(pilot.get("source")):
            errs.append("pilot 需要 passed=true 和 source（Tier-1 未过就止损）")
        spent, cap = pilot.get("cost"), plan.get("cost_cap")
        rem = pilot.get("confirm_cost_cap")
        if not (rb.number(spent) and rb.number(rem) and rb.number(cap) and 0 <= spent <= cap and 0 <= rem <= cap - spent):
            errs.append("pilot.cost / confirm_cost_cap 与 plan.cost_cap 不自洽（需 0≤cost≤cap 且 0≤confirm_cost_cap≤cap−cost）")
        if plan.get("statistical") and not rb.validate_g37(pilot.get("g37"), strict_full=True):
            errs.append("statistical 题的 pilot.g37 缺完整校准回执（G37）")
    if result is not None:
        for k in ("headline", "source"):
            if not rb.present(result.get(k)):
                errs.append(f"result.{k} 缺")
        if not rb.number(result.get("estimate")):
            errs.append("result.estimate 需为数值（与 audit_manifest 同名 headline 一致）")
    return errs


def measured_gpuh(topic: str, qdir: Path) -> float | None:
    """GPUh this topic actually used through the task queue (started→ended), to backfill self-reported cost."""
    store = qdir / "gpu_tasks.json"
    if not store.is_file():
        return None
    try:
        d = json.loads(store.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    tot = 0.0
    for t in d.get("tasks", []):
        if t.get("topic") == topic and t.get("started_at") and t.get("ended_at"):
            tot += max(0.0, float(t["ended_at"]) - float(t["started_at"])) / 3600
    return round(tot, 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "build"):
        s = sp.add_parser(name)
        s.add_argument("--scope", required=True)
        s.add_argument("--probe")
        s.add_argument("--pilot")
        s.add_argument("--result")
        if name == "build":
            s.add_argument("--id", required=True)
            s.add_argument("--version-tag", default="v1", help="题目版本名（state 里的 v1/v2…）")
            s.add_argument("--out-dir", required=True, help="证据包父目录，如 experiments/<目录>/review")
            s.add_argument("--topic", default="")
            s.add_argument("--measured-gpuh-topic", default="", help="按任务队列实测回填 probe/pilot 成本的题号")
            s.add_argument("--queue-dir", default=str(Q_DEFAULT))
    a = ap.parse_args(argv)

    brief, plan = _scope_parts(_load(a.scope))
    probe = _probe_part(_load(a.probe)) if a.probe else None
    pilot = _pilot_part(_load(a.pilot)) if a.pilot else None
    result = _result_part(_load(a.result)) if a.result else None

    if a.cmd == "build" and a.measured_gpuh_topic and probe is not None:
        m = measured_gpuh(a.measured_gpuh_topic, Path(a.queue_dir))
        if m is not None and (not rb.number(probe.get("cost")) or probe["cost"] < 0.5 * m):
            print(f"COST_BACKFILL probe.cost {probe.get('cost')} -> {m} GPUh（任务队列实测）")
            probe = dict(probe, cost=m)

    errs = check(brief, plan, probe, pilot, result)
    if errs:
        print("CONTRACT_FAIL（路由器会据此判 HOLD/STOP；字段问题当场补齐，科学否决就止损）:")
        for e in errs:
            print(f"  - {e}")
        return 1
    if a.cmd == "check":
        print("CONTRACT_OK")
        return 0

    ev = {"id": a.id, "version": a.version_tag, "brief": brief, "plan": plan, "probe": probe or {}, "pilot": pilot or {}}
    if a.topic:
        ev["topic"] = a.topic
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
    print(f"EVIDENCE_OK {path}\nversion={ver}")
    print("enqueue（在设了 AUTO_RESEARCH_MODE=explore 的命令里运行）:")
    print(f"  python -X utf8 {Q_DEFAULT / 'wait_job_done.py'} --enqueue-review {a.id} --role {role} "
          f"--evidence-version {ver} --dir \"{out}\" --note {name} --cid <本对话ID>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
