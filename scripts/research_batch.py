"""Batch router for existing agents. JSONL in, one compact JSON event per item out."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if __package__:
    from .offline_queue import wait_job_done as queue
else:
    try:
        from offline_queue import wait_job_done as queue
    except ImportError:
        import wait_job_done as queue

_DEFAULT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _DEFAULT_ROOT if (_DEFAULT_ROOT / "experiments").is_dir() else (_DEFAULT_ROOT / "auto-research")
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
BRIEF = ("loss", "prior", "gap", "baseline", "falsifier")
PLAN = ("axis", "unit", "guard", "stop", "split")
FIELDS = ("brief", "plan", "probe", "pilot", "result", "checks")
# Three work requests per idea. Reviews are separate: auditor before Tier-2, controller after it.
STAGES = ("scope", "probe", "confirm")
STAGE_FIELDS = {"scope": ("brief", "plan"), "probe": ("probe", "pilot"), "confirm": ("result",)}
PAID = ("probe", "confirm")
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
HUB_FILES = {"auditor": "early_auditor_id.txt", "controller": "lead_controller_id.txt"}


def digest(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def valid_gpuh(v):
    """A reported GPUh amount: finite and non-negative."""
    return number(v) and v >= 0


def present(v):
    return isinstance(v, str) and v.strip().lower() not in ("", "unknown", "?", "未知", "n/a")


def ready(plan):
    return (all(present(plan.get(k)) for k in PLAN)
            and all(number(plan.get(k)) for k in ("target", "minimum", "cost_cap"))
            and plan["target"] >= plan["minimum"] and plan["cost_cap"] >= 0)


def screen(row):
    brief = row.get("brief", {})
    missing = [k for k in BRIEF if not present(brief.get(k))]
    return dict(id=row["id"], missing=missing, **{k: str(brief.get(k) or "未知")[:120] for k in BRIEF},
                covered=brief.get("covered") is True, cost=row.get("plan", {}).get("cost_cap"))


def rank_key(row):
    try:
        view = screen(row)
        # Complete problem evidence first, then fewer recent direct neighbours, then cheaper falsification.
        # crowding is a count the scope agent reports; unknown is never treated as novel. Never a probability.
        crowd = row.get("brief", {}).get("crowding")
        return (view["covered"], len(view["missing"]),
                max(crowd, 1) if number(crowd) and crowd >= 0 else math.inf,
                view["cost"] if number(view["cost"]) else math.inf, str(row["id"]))
    except (ValueError, KeyError, AttributeError, TypeError):
        return (True, 99, math.inf, math.inf, "")


def card(row, reason=None):
    """All effect estimates are signed improvements over the strongest comparator."""
    view = screen(row)
    plan, obs, checks = (row.get(k, {}) for k in ("plan", "result", "checks"))
    out = dict(view, version=row.get("version"), decision="HOLD", expectation="未知",
               useful="未知", axis=plan.get("axis"), unit=plan.get("unit"),
               target=plan.get("target"), minimum=plan.get("minimum"),
               estimate=obs.get("estimate"), ci=obs.get("ci"), evidence=obs.get("source"),
               worst=obs.get("worst"), objection=checks.get("objection"))
    probe = row.get("probe") or {}
    # Costs are cumulative: the latest stage's own cost is the spend; a failed probe ends the idea at its own.
    costs = [probe.get("cost")] if probe.get("duel_passed") is False else \
        [c.get("cost") for c in (obs, row.get("pilot") or {}, probe)]
    if any(map(valid_gpuh, costs)):
        out["actual_cost"] = next(c for c in costs if valid_gpuh(c))
    out["write_authorized"] = False  # P0-06: no card state ever auto-authorizes paper writing
    if isinstance(row.get("advisory_evidence"), list):
        out["advisory_evidence"] = list(row["advisory_evidence"])
    # P0-06: explicit REJECT handling (governance/integrity violation escalation, never silent scientific STOP).
    raw_verdict = str(checks.get("raw_verdict") or checks.get("verdict") or "").strip().upper()
    if raw_verdict == "REJECT":
        return dict(out, decision="HOLD", escalation="VIOLATION_REJECT", raw_verdict="REJECT",
                    reason=checks.get("report") or checks.get("objection") or "审查裁决 REJECT（违规/造假升级，禁止静默归为科学失败）")
    if reason:
        return dict(out, reason=reason)
    if view["covered"] or checks.get("refuted") is True:
        return dict(out, decision="STOP", reason="近邻已覆盖或核心主张已被证伪")
    if view["missing"] or row.get("brief", {}).get("covered") is not False or not ready(plan):
        return dict(out, reason="缺问题证据或事前计划")
    if plan.get("statistical") and not validate_g37(row.get("pilot", {}).get("g37"), strict_full=False):
        return dict(out, reason="G37 未核实")
    if not present(obs.get("source")) or not present(obs.get("worst")):
        return dict(out, reason="缺原始定位或最差条件")
    if not number(obs.get("cost")) or not 0 <= obs["cost"] <= plan["cost_cap"]:
        return dict(out, reason="成本缺失或超过计划")
    if not all(checks.get(k) is True for k in ("independent", "fair", "replayed", "novel", "holdout")):
        return dict(out, reason="独立性、公平、复算、近邻差异或留出未确认")
    if not present(checks.get("objection")) or not present(checks.get("report")):
        return dict(out, reason="缺独立反方意见或复核记录")
    out.update(report=checks["report"], actual_cost=obs["cost"])
    ci = obs.get("ci")
    if not (number(obs.get("estimate")) and isinstance(ci, list) and len(ci) == 2
            and all(map(number, ci)) and ci[0] <= ci[1]):
        return dict(out, reason="估计或区间缺失")
    lo, hi = ci
    out["expectation"] = ("超过" if lo > plan["target"] else
                          "低于" if hi < plan["target"] else "与预期相容")
    out["useful"] = ("达到" if lo >= plan["minimum"] else
                     "不足" if hi < plan["minimum"] else "不确定")
    if obs.get("guard_ok") is False or hi < plan["minimum"]:
        return dict(out, decision="STOP", reason="护栏不通过或上界仍不足")
    if obs.get("guard_ok") is not True:
        return dict(out, reason="护栏未知")
    if not present(row.get("version")):
        return dict(out, reason="缺证据版本")
    if lo >= plan["minimum"]:
        return dict(out, decision="WRITE_CANDIDATE", reason="留出收益和护栏达标，供选择")
    test = checks.get("one_test", {})
    if (all(present(test.get(k)) for k in ("test", "if_pass", "if_fail"))
            and number(test.get("cost_cap")) and 0 <= test["cost_cap"] <= plan["cost_cap"] - obs["cost"]):
        return dict(out, decision="ONE_TEST", reason="区间跨界", test=test)
    return dict(out, reason="区间跨界，缺可负担的单项验证")


def _words(text):
    text = str(text or "").lower()
    out = set(w for w in re.findall(r"[a-z][a-z0-9_-]{2,}", text))
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    out.update(cjk[i:i + 2] for i in range(len(cjk) - 1))
    return out


def tombstone_hints(data, k=3):
    """Closest eliminated ideas from the ledger, so the scope agent reads their cause of death first."""
    try:
        ledger = json.loads((ROOT / "docs/ideas/master_idea_ledger.json").read_text(encoding="utf-8"))
        tags = json.loads((ROOT / "dashboard/idea_tags.json").read_text(encoding="utf-8")).get("assignments", {})
    except (OSError, ValueError):
        return []
    query = _words(" ".join(str(data.get(f) or "") for f in ("topic", "brief")))
    scored = []
    for it in ledger.get("ideas", []):
        if not str(it.get("evidence_level", "")).upper().startswith("L0"):
            continue
        a = tags.get(it.get("id"), {})
        blob = " ".join(str(it.get(f) or "") for f in ("name", "core_thesis", "sac_flags")) + " " + \
            " ".join(a.get("keywords") or [])
        score = len(query & _words(blob))
        if score:
            scored.append((-score, it["id"], dict(id=it["id"], name=str(it.get("name"))[:80],
                                                  failure_code=a.get("failure_code"),
                                                  lesson=str(it.get("sac_flags") or it.get("verdict") or "")[:160])))
    return [x[2] for x in sorted(scored)[:k]]


def _fingerprint(directory):
    """Content hash of what the gates read (manifest, its raw JSONs, novelty log, public data);
    path/size/mtime for everything else, so large artefacts are not re-hashed on every call."""
    h = hashlib.sha256()
    key_files = {directory / "audit_manifest.json", directory / "novelty_audit_log.json"}
    key_files.update((directory / "data_public").rglob("*.json") if (directory / "data_public").is_dir() else [])
    try:
        manifest = json.loads((directory / "audit_manifest.json").read_text(encoding="utf-8"))
        for head in manifest.get("headlines", []) if isinstance(manifest, dict) else []:
            if isinstance(head, dict) and isinstance(head.get("json_path"), str):
                key_files.add((ROOT.resolve() / head["json_path"]).resolve())
    except (OSError, ValueError):
        pass
    for path in sorted(key_files):
        if path.is_file():
            h.update(path.as_posix().encode() + b"|" + hashlib.sha256(path.read_bytes()).digest())
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            st = path.stat()
            h.update(f"{path.relative_to(directory).as_posix()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def agent(stage, row, cfg, key):
    """Only the operator can select an adapter. No commands from data or logs."""
    payload = dict(action=stage, key=key, item=row)
    proc = subprocess.run([sys.executable, str(cfg.worker)], input=json.dumps(payload),
                          capture_output=True, encoding="utf-8", timeout=cfg.timeout,
                          env={**os.environ, "AUTO_RESEARCH_MODE": cfg.mode})
    if proc.returncode:
        raise ValueError(f"{stage} adapter exited {proc.returncode}")
    result = json.loads(proc.stdout)
    if not isinstance(result, dict) or not result:
        raise ValueError(f"{stage} adapter returned no receipt")
    return result


def approval(iid, role, version, evidence):
    path = queue.REVIEW_QUEUE_FILE
    with queue._state_lock(path):
        if not path.exists() and path.with_suffix(".backup.json").exists():
            raise ValueError("missing queue, check backup")
        rows = queue._read_reviews(path)["items"] if path.exists() else []
        rec = next((r for r in rows if (r["idea_id"], r["role"], r["version"]) ==
                    (iid, role, version)), None)
    if rec is None:
        with redirect_stdout(sys.stderr):
            code = queue.manage_review_queue("enqueue", iid, role, version=version,
                                             exp_dir=str(evidence.parent), note=evidence.name)
        if code:
            raise ValueError(f"queue unavailable {code}")
        return "PENDING"
    if rec["status"] == "RESOLVED":
        return rec["verdict"]
    return rec["status"]


def validate_g37(g37, strict_full=True):
    if not isinstance(g37, dict) or g37.get("g37_release_ok") is not True:
        return False
    if not strict_full and set(g37.keys()) == {"g37_release_ok"}:
        return True
    from experiments.common.tier1_harness import verify_g37_receipt
    return verify_g37_receipt(g37)["recomputed_release_ok"]


def validate_probe(probe):
    from experiments.common import tier1_harness as th
    args = probe["inputs"]
    keys = ("oracle_or_nominal_sr", "baseline_srs", "probe_seeds", "tier1_holdout_seeds",
            "probe_state_ids", "holdout_state_ids", "alt_metric_ratio")
def _compute_duel_alt_ratio(duel_alt: dict, baseline_keys: set[str]) -> float:
    """Recompute worst-case alternative-metric duel ratio from raw values (P0-04)."""
    if not isinstance(duel_alt, dict):
        raise ValueError("duel_alt must be an object with metric/direction/ours/ablation/baselines")
    metric = str(duel_alt.get("metric") or "").strip()
    direction = str(duel_alt.get("direction") or "").strip().lower()
    if not metric or direction not in ("higher", "lower"):
        raise ValueError("duel_alt requires non-empty metric and direction in ('higher', 'lower')")
    if not (number(duel_alt.get("ours")) and number(duel_alt.get("ablation"))):
        raise ValueError("duel_alt requires numeric ours and ablation")
    baselines = duel_alt.get("baselines")
    if not isinstance(baselines, dict) or set(baselines.keys()) != baseline_keys or not baselines:
        raise ValueError("duel_alt.baselines keys must match inputs.baseline_srs exactly")
    if not all(number(v) for v in baselines.values()):
        raise ValueError("duel_alt.baselines values must be finite numbers")
    o_val, a_val = float(duel_alt["ours"]), float(duel_alt["ablation"])
    b_vals = [float(v) for v in baselines.values()]
    if direction == "higher":
        best_b = max(b_vals)
        if best_b <= 0 or a_val <= 0:
            raise ValueError("duel_alt(higher) requires positive baseline and ablation values")
        return min(o_val / best_b, o_val / a_val)
    best_b = min(b_vals)
    if o_val <= 0:
        raise ValueError("duel_alt(lower) requires positive ours value")
    return min(best_b / o_val, a_val / o_val)


def diagnose_probe(probe: dict) -> dict:
    """Classify probe receipt into PASS | CONTRACT_MISSING | INFRA_ERROR | SCIENCE_FAIL (P0-04).

    Never turns missing fields or infrastructure failures into a scientific L0 failure.
    """
    from experiments.common import tier1_harness as th
    if not isinstance(probe, dict) or not probe:
        return {"status": "CONTRACT_MISSING", "reason": "probe 为空或非对象"}
    if probe.get("infra_error") or str(probe.get("status", "")).lower() in ("infra_failed", "infra_error", "timeout", "oom"):
        return {"status": "INFRA_ERROR", "reason": str(probe.get("infra_error") or probe.get("error") or probe.get("status"))}
    args = probe.get("inputs")
    if not isinstance(args, dict):
        return {"status": "CONTRACT_MISSING", "reason": "probe.inputs 缺失"}
    keys = ("oracle_or_nominal_sr", "baseline_srs", "probe_seeds", "tier1_holdout_seeds",
            "probe_state_ids", "holdout_state_ids", "alt_metric_ratio")
    # Thresholds (min_solvable_sr/min_headroom_sr/min_alt_ratio) stay at the harness defaults: a receipt never sets them.
    try:
        receipt = th.evaluate_gate0_probe(**{k: args[k] for k in keys if k in args})
    except (KeyError, TypeError, ValueError, AssertionError) as exc:
        return {"status": "CONTRACT_MISSING", "reason": f"gate0 inputs invalid: {exc}"}
    if not receipt["gate0_passed"]:
        return {"status": "SCIENCE_FAIL", "reason": "Gate-0 余量或 Oracle 门槛未通过（有效实验负结果）"}
    try:
        if "obs_by_regime" in probe:
            th.assert_zero_t0_leakage(probe["obs_by_regime"], atol=float(probe.get("t0_atol", 1e-6)))
        if "arm_configs" in probe:
            th.assert_arm_parity(probe["arm_configs"])
    except (KeyError, TypeError, ValueError, AssertionError) as exc:
        return {"status": "CONTRACT_MISSING", "reason": f"probe guard assertion failed: {exc}"}
    if not present(probe.get("source")) or type(probe.get("duel_passed")) is not bool:
        return {"status": "CONTRACT_MISSING", "reason": "missing duel evidence (source/duel_passed)"}

    base_map = args.get("baseline_srs") or {}
    best_base = max(float(v) for v in base_map.values())
    sr_ok = False
    if number(probe.get("ours_sr")) and number(probe.get("ablation_sr")):
        ours_sr, abl_sr = float(probe["ours_sr"]), float(probe["ablation_sr"])
        if not (0.0 <= ours_sr <= 1.0 and 0.0 <= abl_sr <= 1.0):
            return {"status": "CONTRACT_MISSING", "reason": "probe duel SR must be in [0.0, 1.0]"}
        sr_ok = (ours_sr - best_base >= 0.05 - 1e-9) and (ours_sr - abl_sr >= 0.05 - 1e-9)

    ratio_ok = False
    has_raw_alt = "duel_alt" in probe and probe["duel_alt"] is not None
    has_bare_ratio = "duel_alt_ratio" in probe and probe["duel_alt_ratio"] is not None
    if has_raw_alt:
        try:
            computed = _compute_duel_alt_ratio(probe["duel_alt"], set(base_map.keys()))
        except ValueError as exc:
            return {"status": "CONTRACT_MISSING", "reason": f"duel_alt invalid: {exc}"}
        if has_bare_ratio:
            if not number(probe["duel_alt_ratio"]):
                return {"status": "CONTRACT_MISSING", "reason": "duel_alt_ratio non-numeric"}
            if abs(float(probe["duel_alt_ratio"]) - computed) > 1e-3 * max(1.0, abs(computed)):
                return {"status": "CONTRACT_MISSING",
                        "reason": f"duel_alt_ratio={probe['duel_alt_ratio']} contradicts recomputed {computed:.4f}"}
        ratio_ok = computed >= 2.0 - 1e-9
    elif has_bare_ratio:
        if not sr_ok:
            # Legacy bare ratio without raw duel_alt: cannot verify -> CONTRACT_MISSING (do NOT falsely mark L0!)
            return {"status": "CONTRACT_MISSING",
                    "reason": "legacy duel_alt_ratio present without raw duel_alt (metric/direction/ours/ablation/baselines); backfill raw values"}
        # If pure SR already passes, do not falsely kill a legacy package that merely carried an extra duel_alt_ratio.

    if "ours_sr" in probe or "ablation_sr" in probe or has_raw_alt or has_bare_ratio:
        if not (sr_ok or ratio_ok):
            return {"status": "SCIENCE_FAIL", "reason": "Stage-0b 双净胜未达标（有效实验负结果）"}
    if not probe["duel_passed"]:
        return {"status": "SCIENCE_FAIL", "reason": "probe.duel_passed 为 false（有效实验负结果）"}
    return {"status": "PASS", "reason": "ok", "sr_ok": sr_ok, "ratio_ok": ratio_ok}


def validate_probe(probe):
    """Backward-compatible boolean wrapper over diagnose_probe (raises ValueError on CONTRACT_MISSING)."""
    res = diagnose_probe(probe)
    if res["status"] == "PASS":
        return True
    if res["status"] == "SCIENCE_FAIL":
        return False
    raise ValueError(f"{res['status']}: {res['reason']}")


def preflight(data, final=False, folder=None, before_results=False):
    """Strict preflight. Cached per (inputs, gate-relevant file contents, ledger, day); any change re-runs it.

    before_results: the first probe has no results yet, so a missing audit_manifest.json is not an error there.
    """
    try:
        import audit_preflight as ap
    except ImportError:
        from scripts import audit_preflight as ap
    name = data["plan"].get("experiment")
    if not present(name):
        raise ValueError("plan needs experiment path")
    root = ROOT.resolve()
    directory = (root / name).resolve()
    if directory.parent != root / "experiments" or not directory.is_dir():
        raise ValueError("expected experiments/<directory>")
    cache = folder / "preflight.ok" if folder and not final else None
    stamp = None
    if cache:
        ledger = ap.LEDGER.stat() if ap.LEDGER.is_file() else None
        stamp = digest([data, _fingerprint(directory), before_results, time.strftime("%Y-%m-%d"),
                        [ledger.st_size, ledger.st_mtime_ns] if ledger else None])
        if cache.is_file() and cache.read_text(encoding="utf-8") == stamp:
            return
    stage = "probe" if before_results else "confirm"
    report = ap.audit_dir(directory, strict=True, stage=stage)
    # Public-data provenance only blocks what depends on it: the final card and writing.
    blocking = ("[G5]", "[G6]", "[G8]", "[G14]", "[G34]")
    failures = report.errors + [w for w in report.warns if w.startswith(blocking) or (
        final and w.startswith(("[G38]", "[G39]")) and "data_public" in w)]
    if failures:
        raise ValueError("preflight blocked: " + failures[0])
    mpath = directory / "audit_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() or not before_results else {}
    if manifest.get("idea_id", data["id"]) != data["id"]:
        raise ValueError("manifest idea mismatch")
    if final:
        result = data["result"]
        hits = [h for h in manifest["headlines"] if h.get("name") == result.get("headline")]
        if len(hits) != 1 or not present(result.get("headline")):
            raise ValueError("result needs one named verifiable headline")
        h = hits[0]
        unit, value = h.get("unit"), h["method_sr"]
        if "baseline_sr" in h:
            value -= h["baseline_sr"]
            if unit == "fraction":
                value *= 100
            unit = "pp"
        if unit != data["plan"]["unit"] or not number(result.get("estimate")) or not math.isclose(
                value, result["estimate"], abs_tol=0.005):
            raise ValueError("card effect or unit differs from the verified headline")
    if cache:
        cache.write_text(stamp, encoding="utf-8")


def _hub(role):
    path = queue.STATE_DIR / HUB_FILES[role]
    try:
        return path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    except OSError:
        return ""


def _packet(folder, name, obj):
    path = folder / name
    if not path.exists():
        queue._atomic_write_json(path, obj)
    elif digest(json.loads(path.read_text(encoding="utf-8"))) != digest(obj):
        raise ValueError(f"{name} changed after review was requested")
    return path


def advance(row, cfg, folder):
    iid, version = row["id"], row["version"]
    work = folder / "work.json"
    data = json.loads(work.read_text(encoding="utf-8")) if work.exists() else dict(id=iid, version=version)
    if cfg.mode == "write":
        # Read only the frozen candidate. Never accept authorization from JSONL.
        saved = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        token = f"{iid}@{digest(data)}"
        if (token not in cfg.authorize or saved.get("token") != token or
                saved["decision"] != "WRITE_CANDIDATE" or card(data)["decision"] != saved["decision"]):
            raise ValueError("no matching candidate and user authorization")
        preflight(data, final=True, folder=folder)
        receipt = folder / f"{cfg.scope}.json"
        if receipt.exists():
            done = json.loads(receipt.read_text(encoding="utf-8"))
            if not isinstance(done, dict) or done.get("key") != f"{iid}@{digest(data)}:{cfg.scope}":
                raise ValueError(f"{cfg.scope} receipt does not answer this version")
            return dict(id=iid, action="ALREADY_DELIVERED", scope=cfg.scope)
        return dispatch(cfg.scope, data, cfg, folder)

    # Completed stages are frozen. Imported observations belong in read-only review.
    if any(field in row for field in ("probe", "pilot", "result", "checks")):
        raise ValueError("use review for existing results, not explore")
    legacy = [n for n in ("brief.json", "plan.json", "pilot.json", "result.json", "checks.request.json")
              if (folder / n).exists()]
    if legacy:
        raise ValueError(f"six-stage state ({legacy[0]}) from the old router: use a new --state or version")
    for field in ("topic", "brief", "plan"):
        if row.get(field) is not None:
            if field in data and data[field] != row[field]:
                raise ValueError(f"changed {field}: use a new version")
            if field not in data and started(folder, "scope"):
                raise ValueError(f"added {field} after the scope request: use a new version")
            data[field] = row[field]
    if (folder / "card.json").exists():
        saved = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        if saved["token"] != f"{iid}@{digest(data)}":
            raise ValueError("card evidence changed")
        return saved

    def save():
        if not work.exists() or json.loads(work.read_text(encoding="utf-8")) != data:
            queue._atomic_write_json(work, data)

    def finish(reason=None, stop=False):
        save()
        result = card(data, reason)
        if stop:
            result["decision"] = "STOP"
        result["token"] = f"{iid}@{digest(data)}"
        queue._atomic_write_json(folder / "card.json", result)
        return result

    def take(stage, required, hints=None):
        """Dispatch one work request; merge its fields. Returns a WAIT event or None."""
        result = dispatch(stage, data, cfg, folder, hints)
        if result.get("action", "").startswith("WAIT_"):
            return result
        for field in STAGE_FIELDS[stage]:
            if field in data:
                continue
            if isinstance(result.get(field), dict):
                data[field] = result[field]
            elif field in required:
                raise ValueError(f"{stage} receipt lacks {field}")
        save()
        return None

    save()
    if isinstance(data.get("brief"), dict) and data["brief"].get("covered") is True:
        return finish()
    # 1. Scope: problem evidence and frozen plan, 0 GPU.
    if "brief" not in data or ("plan" not in data and not (folder / "scope.json").is_file()):
        wait = take("scope", ("brief",), hints=tombstone_hints(data))
        if wait:
            return wait
    elif "plan" not in data:
        # A brief pre-filled in the batch row skipped the merge above, so the scope receipt's plan was never read
        # (12-16: nine v1 cards went HOLD with a complete plan sitting in scope.json). Merge it only when the
        # receipt answers exactly this data; anything else keeps the old outcome (incomplete plan -> card).
        rec = json.loads((folder / "scope.json").read_text(encoding="utf-8"))
        if isinstance(rec, dict) and rec.get("key") == f"{iid}@{digest(data)}:scope" and isinstance(rec.get("plan"), dict):
            data["plan"] = rec["plan"]
            save()
    view = screen(data)
    if view["covered"] or view["missing"] or data["brief"].get("covered") is not False:
        return finish()
    if not ready(data.get("plan") or {}):
        return finish("事前计划不完整")

    # 2. Gate-0 probe, then Tier-1 in the same request. The agent stops after a failed probe.
    if "probe" not in data:
        if not started(folder, "probe"):
            gate = getattr(cfg, "gate", None)
            if gate and not gate(iid, data, "probe"):
                return dict(id=iid, action="READY_FOR_PROBE")
            preflight(data, folder=folder, before_results=True)
        wait = take("probe", ("probe",))
        if wait:
            return wait
    if not validate_probe(data["probe"]):
        return finish("强基线缺口或双净胜未通过", True)
    pilot = data.get("pilot")
    if not isinstance(pilot, dict):
        return finish("探针通过但缺 Tier-1 回执")
    if pilot.get("passed") is not True or not present(pilot.get("source")):
        return finish("Tier-1 未通过或缺证", pilot.get("passed") is False)
    if data["plan"].get("statistical") and not validate_g37(pilot.get("g37"), strict_full=True):
        return finish("G37 缺校准或坏代理检出证据")

    # 3. Auditor gates the confirmation budget, on sanitized pre-confirmation evidence.
    spent, cap, remaining = pilot.get("cost"), data["plan"]["cost_cap"], pilot.get("confirm_cost_cap")
    if not (number(spent) and number(remaining) and 0 <= spent <= cap and 0 <= remaining <= cap - spent):
        return finish("确认阶段剩余预算未核实或不足")
    before = {k: data[k] for k in ("id", "version", "brief", "plan", "probe", "pilot")}
    if "topic" in data:
        before["topic"] = data["topic"]
    audit_id = digest(before)
    verdict = approval(iid, "auditor", audit_id, _packet(folder, "evidence.json", before))
    if verdict == "PENDING":
        return dict(id=iid, action="WAIT_AUDITOR", evidence_version=audit_id)
    if verdict != "PASS":
        return finish(f"auditor: {verdict}", verdict in ("STOP", "REJECT"))

    # 4. Confirmation (Tier-2 holdout).
    if "result" not in data:
        if not started(folder, "confirm"):
            gate = getattr(cfg, "gate", None)
            if gate and not gate(iid, data, "confirm"):
                return dict(id=iid, action="READY_FOR_CONFIRM")
            preflight(data, folder=folder)
        wait = take("confirm", ("result",))
        if wait:
            return wait

    # 5. Controller reviews the actual result and supplies the independent checks.
    if "checks" not in data:
        after = dict(before, result=data["result"])
        ctrl_id = digest(after)
        verdict = approval(iid, "controller", ctrl_id, _packet(folder, "evidence_result.json", after))
        if verdict == "PENDING":
            return dict(id=iid, action="WAIT_CONTROLLER", evidence_version=ctrl_id)
        if verdict != "PASS":
            return finish(f"controller: {verdict}", verdict in ("STOP", "REJECT"))
        path = folder / "checks.json"
        if not path.is_file():
            return dict(id=iid, action="WAIT_CONTROLLER_CHECKS", evidence_version=ctrl_id)
        checks = json.loads(path.read_text(encoding="utf-8"))
        hub = _hub("controller")
        if not hub:
            return dict(id=iid, action="WAIT_CONTROLLER_ID", evidence_version=ctrl_id,
                        reason="未配置 lead_controller_id.txt，无法核对复核人，保留待复核")
        if checks.get("evidence_version") != ctrl_id:
            return finish("缺与本次结果对应的总控复核记录")
        if checks.get("reviewer") != hub:
            return finish("总控复核人身份不符")
        data["checks"] = {k: v for k, v in checks.items() if k != "evidence_version"}
    preflight(data, final=True, folder=folder)
    return finish()


def started(folder, stage):
    return any((folder / f"{stage}.{suffix}").exists() for suffix in ("sent", "request.json", "json"))


def dispatch(stage, data, cfg, folder, hints=None):
    key = f"{data['id']}@{digest(data)}:{stage}"
    receipt = folder / f"{stage}.json"
    claim = folder / f"{stage}.claim.json"
    if claim.is_file():
        # A host attempt's official receipt counts only after the host promoted it (exit 0 + checks).
        try:
            info = json.loads(claim.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        if info.get("attempt") and info.get("status") != "PROMOTED":
            return dict(id=data["id"], action="WAIT_" + stage.upper(), key=key, request=str(folder / f"{stage}.request.json"))
    if receipt.is_file():
        result = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or result.get("key") != key:
            raise ValueError(f"{stage} receipt does not answer request {key}")
        return result
    sent = folder / f"{stage}.sent"
    if sent.exists():
        raise ValueError(f"{key} sent without receipt, reconcile before retry")
    if not cfg.worker:
        request = folder / f"{stage}.request.json"
        if not request.exists():
            queue._atomic_write_json(request, dict(action=stage, key=key, item=data,
                                                   **({"hints": hints} if hints else {})))
        return dict(id=data["id"], action="WAIT_" + stage.upper(), key=key, request=str(request))
    # Claim before dispatch. An interrupted worker requires reconciliation, not a duplicate GPU job.
    if (folder / f"{stage}.request.json").exists():
        raise ValueError("filesystem request outstanding, cannot switch adapter mid-stage")
    sent.write_text(key, encoding="utf-8")
    answer = agent(stage, data, cfg, key)
    if answer.get("key", key) != key:
        raise ValueError(f"{stage} worker answered another request")
    result = dict(answer, key=key)
    queue._atomic_write_json(receipt, result)
    if cfg.mode == "write":
        return dict(id=data["id"], action="DELIVERED", scope=stage)
    return result


def route(row, cfg):
    if cfg.mode == "survey":
        return screen(row)
    if cfg.mode == "review":
        return card(row)
    iid, version = row["id"], row["version"]
    if not TOKEN.fullmatch(iid) or iid != iid.upper() or not TOKEN.fullmatch(version):
        raise ValueError("expected uppercase id and safe version")
    folder = cfg.state / iid / version
    if not folder.resolve().is_relative_to(cfg.state.resolve()):
        raise ValueError("unsafe state directory")
    if cfg.mode == "explore":
        folder.mkdir(parents=True, exist_ok=True)
    with queue._state_lock(folder / "item.json"):
        return advance(row, cfg, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("survey", "review", "explore", "write"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--state", type=Path, default=ROOT / "_scratch" / "batch")
    parser.add_argument("--worker", type=Path, help="trusted local Python adapter, never from JSONL")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--follow-sec", type=int, default=0,
                        help="bounded local wait for receipts and reviews, only emit changes")
    parser.add_argument("--authorize", action="append", default=[])
    parser.add_argument("--scope", choices=("outline", "draft", "revise"))
    parser.add_argument("--retire", nargs=2, metavar=("LANE", "CID"))
    cfg = parser.parse_args()
    if cfg.mode == "write" and not (cfg.authorize and cfg.scope):
        parser.error("write needs explicit --authorize ID@HASH and --scope")
    if cfg.timeout < 1 or cfg.follow_sec < 0:
        parser.error("invalid timeout")
    if cfg.mode in ("review", "survey") and cfg.follow_sec:
        parser.error("read-only mode does not wait for jobs")
    if cfg.mode in ("review", "survey") and (cfg.worker or cfg.retire):
        parser.error("read-only mode cannot dispatch or retire")
    if cfg.mode != "explore" and cfg.retire:
        parser.error("retire only after a single completed exploration")
    if cfg.mode == "explore" and os.environ.get("AUTO_RESEARCH_MODE") in ("survey", "review", "write"):
        parser.error("cannot escalate this task to explore")
    if cfg.mode == "write" and os.environ.get("AUTO_RESEARCH_MODE") in ("survey", "review", "explore"):
        parser.error("cannot escalate this task to write")
    if cfg.worker and not cfg.worker.is_file():
        parser.error("missing worker")
    rows = []
    failed = False
    for line_no, line in enumerate(cfg.input.read_text(encoding="utf-8").splitlines(), 1):
        try:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                rows.append(row)
        except ValueError as exc:
            print(json.dumps(dict(line=line_no, error=str(exc))))
            failed = True
    if cfg.retire and (len(rows) != 1 or failed):
        parser.error("--retire requires one valid item")
    if cfg.mode in ("explore", "survey"):
        rows.sort(key=rank_key)
    if cfg.mode == "explore":
        ids = [str(row.get("id")) for row in rows if "id" in row]
        if len(set(ids)) != len(ids):
            parser.error("use one active version per idea per batch")
    deadline = time.monotonic() + cfg.follow_sec
    previous = {}
    while rows:
        waiting = []
        for row in rows:
            try:
                event = route(row, cfg)
                if cfg.retire and "decision" in event:
                    with redirect_stdout(sys.stderr):
                        if queue.enroll_nv_lane(*cfg.retire, retire=True):
                            raise ValueError("lane retirement failed")
                if event.get("action", "").startswith("WAIT_"):
                    waiting.append(row)
                if previous.get(id(row)) != event:
                    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
                    previous[id(row)] = event
            except (ValueError, KeyError, OSError, AssertionError, AttributeError, TypeError,
                    OverflowError, subprocess.TimeoutExpired) as exc:
                print(json.dumps(dict(id=row.get("id"), error=str(exc)), ensure_ascii=False), flush=True)
                failed = True
        remaining = deadline - time.monotonic()
        if not waiting or remaining <= 0:
            break
        rows = waiting
        time.sleep(min(5, remaining))
    return int(failed)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
