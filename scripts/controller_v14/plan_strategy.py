"""Local, one-shot strategy admission and research history."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
import re

from plan_science import DIGEST, description, fields, identifier, reference_list, text


DIMENSIONS = {"neighbors", "nonlearning", "alternatives", "mathematics", "cost", "contribution"}
LITERATURE = {"neighbors", "nonlearning", "alternatives"}
GATES = {"external_overlap", "cost", "baseline_headroom", "publication"}
RULES = {"R1", "R2", "R3", "R4", "R5"}
RESULTS = {"science", "endpoint", "contribution"}
REVIEW_FIELDS = {"response", "session", "case", "conversation_id", "expires_at", "dimensions"}
UUID = re.compile(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}\Z")
URL = re.compile(r"https?://[^\s<>()]+\Z")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def research_key(subject):
    return fingerprint({name: subject[name] for name in ("idea", "hypothesis_id", "original_endpoint")})


def utc_stamp(value):
    if not text(value):
        raise ValueError("missing dated Antigravity receipt")
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Antigravity timestamps require a timezone")
    return stamp


def original(root, pointer):
    if not description(pointer, {"path", "sha256"}) or not DIGEST.fullmatch(pointer["sha256"]):
        raise ValueError("invalid original evidence path or digest")
    path = (root / pointer["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("original evidence outside the workspace")
    raw = path.read_bytes()
    if digest(raw) != pointer["sha256"]:
        raise ValueError("original evidence digest changed")
    return path, raw


def verify_case(repo, pointer, response_path, subject, subject_hash, plan, read_object):
    path, raw = original(repo, pointer)
    case = read_object(raw)
    if path.parent != response_path.parent or path.name != "case.json":
        raise ValueError("Antigravity case and response must share their original folder")
    _, blind = original(repo, {"path": case["blind"], "sha256": case["blind_sha256"]})
    _, manifest = original(repo, {"path": case["manifest"], "sha256": case["sha256"]})
    entries = read_object(manifest)
    if not entries:
        raise ValueError("empty Antigravity case evidence manifest")
    for name, checksum in entries.items():
        original(repo, {"path": name, "sha256": checksum})
    if f"Subject-SHA256: {subject_hash}" in blind.decode("utf-8-sig"):
        return
    current = case["current"]
    if (case["original"], current["metric"], current["scope"], current["mechanism"], current["comparator"]) != (
            subject["original_endpoint"], subject["target"], subject["scope"],
            plan["hypothesis"], subject["comparator"]):
        raise ValueError("Antigravity case does not match this endpoint, target, scope, claim, and comparator")


def verify_review(repo, review, subject, plan, read_object, *, trigger_hash=None, exclude_reviewers=()):
    if not isinstance(review, dict) or review.keys() not in (REVIEW_FIELDS, REVIEW_FIELDS | {"background"}):
        raise ValueError("independent Antigravity research or reassessment is missing")
    cid = review["conversation_id"]
    if not text(cid) or not UUID.fullmatch(cid):
        raise ValueError("missing actual Antigravity conversation ID")
    path, raw = original(repo, review["response"])
    session_path, session_raw = original(repo, review["session"])
    response, session = read_object(raw), read_object(session_raw)
    excluded = {entry.casefold() for entry in exclude_reviewers if text(entry)}
    if any(text(value) and value.casefold() in excluded for value in (cid, session.get("codex"))):
        raise ValueError("Antigravity review is not independent of the owning direction or executor")
    now = datetime.now(timezone.utc)
    if (session_path.parent != path.parent or session_path.name != "session.json"
            or response.get("conversation_id") != cid or session.get("id") != cid
            or not text(session.get("codex"))
            or response.get("status") != "SUCCESS" or response.get("denied_actions")
            or not text(response.get("response"))):
        raise ValueError("Antigravity response failed, empty, denied, or not the receipted conversation")
    expires = review["expires_at"]
    opened = utc_stamp(session.get("at"))
    if (opened > now or now >= opened + timedelta(days=90)
            or (expires is not None and now >= utc_stamp(expires))):
        raise ValueError("Antigravity review is expired or future-dated")
    answer = response["response"]
    subject_hash = fingerprint(subject)
    if review["case"] is not None:
        verify_case(repo, review["case"], path, subject, subject_hash, plan, read_object)
    if f"Subject-SHA256: {subject_hash}" not in answer.splitlines():
        raise ValueError("Antigravity response does not match this research subject")
    if trigger_hash is not None and f"Trigger-SHA256: {trigger_hash}" not in answer.splitlines():
        raise ValueError("Antigravity reassessment does not cover these trigger records")
    decisions = [line for line in answer.splitlines() if line.startswith("Decision:")]
    if len(decisions) != 1 or decisions[0] not in ("Decision: continue", "Decision: baseline_once"):
        raise ValueError("Antigravity decision is missing, ambiguous, or does not authorize continuation")
    decision = decisions[0].split()[-1]
    corpus = answer
    if review.get("background") is not None:
        background_path, background_raw = original(repo, review["background"])
        background = read_object(background_raw)
        if (review["case"] is None or background_path.parent != path.parent
                or background.get("conversation_id") != cid or background.get("status") != "SUCCESS"
                or background.get("denied_actions") or not text(background.get("response"))):
            raise ValueError("legacy Antigravity background must be a successful original from the same case")
        corpus += "\n" + background["response"]
    dimensions = review["dimensions"]
    if not fields(dimensions, DIMENSIONS):
        raise ValueError("Antigravity research must cover all six dimensions")
    excerpts = set()
    for name, entry in dimensions.items():
        if (not fields(entry, {"excerpt", "sources"}) or not text(entry["excerpt"])
                or len(entry["excerpt"].strip()) < 24 or entry["excerpt"] not in corpus
                or not isinstance(entry["sources"], list) or not entry["sources"]):
            raise ValueError(f"Antigravity {name} requires a substantive excerpt and cited sources from the response")
        links = 0
        for source in entry["sources"]:
            if text(source) and URL.fullmatch(source) and source in corpus:
                links += 1
            elif isinstance(source, dict) and name not in LITERATURE:
                original(repo, source)
            else:
                raise ValueError(f"Antigravity {name} citation is missing from the response or unchecked")
        if name in LITERATURE and not links:
            raise ValueError(f"Antigravity {name} requires a cited literature URL")
        excerpts.add(" ".join(entry["excerpt"].split()))
    if len(excerpts) != len(DIMENSIONS):
        raise ValueError("independent review repeats an excerpt across research dimensions")
    return decision


def signal(rule, finding, evidence):
    if not text(rule) or rule not in RULES or not text(finding) or not reference_list(evidence):
        raise ValueError("invalid strategic red light or evidence")
    return {"rule": rule, "finding": finding, "evidence": sorted(set(evidence))}


def signal_map(entries):
    if not isinstance(entries, list):
        raise ValueError("strategic signals must be a list")
    found = {}
    for entry in entries:
        if not fields(entry, {"rule", "finding", "evidence"}):
            raise ValueError("invalid strategic signal")
        value = signal(entry["rule"], entry["finding"], entry["evidence"])
        found[fingerprint(value)] = value
    return found


def read_strategy(root, plan, read_object, path=None):
    if path is None:
        path = root / "plans" / "strategy" / f"{plan['code']}.json"
    raw = path.read_bytes()
    strategy = read_object(raw)
    if (not fields(strategy, {"schema_version", "code", "generation", "hub", "plan_id", "subject",
                              "research", "closeout", "signals", "decision", "opportunities"})
            or type(strategy["schema_version"]) is not int or strategy["schema_version"] != 1
            or any(strategy[key] != plan[key] for key in ("code", "generation", "hub", "plan_id"))):
        raise ValueError("strategy does not match this lane, HUB, generation, and plan")
    subject = strategy["subject"]
    if (not description(subject, {"idea", "hypothesis_id", "original_endpoint", "target", "scope",
                                  "mechanism", "comparator"})
            or any(subject[key] != plan[key] for key in ("idea", "hypothesis_id", "original_endpoint"))
            or subject["mechanism"] != plan["hypothesis"]):
        raise ValueError("strategy subject does not match the original hypothesis and endpoint")
    return strategy, digest(raw)


def holds(root, code, read_object):
    found = {}
    for path in (root / "plans" / "strategy" / "holds" / code).glob("*.json"):
        if path.name == "stop.json":
            continue
        value = read_object(path.read_bytes())
        signals = signal_map([value])
        if path.stem not in signals:
            raise ValueError("strategic hold content differs from its original fingerprint")
        found.update(signals)
    return found


def hold_dir(root, code):
    return root / "plans" / "strategy" / "holds" / code


def stopped(root, code):
    return os.path.lexists(hold_dir(root, code) / "stop.json")


def persist_holds(root, code, active, stop_reason):
    records = {key + ".json": value for key, value in active.items()}
    if stop_reason is not None:
        records["stop.json"] = {"code": code, "reason": stop_reason}
    if not records:
        raise ValueError("no active strategic red lights or stop decision to record")
    directory = hold_dir(root, code)
    if directory.resolve() != root.resolve() / "plans" / "strategy" / "holds" / code:
        raise ValueError("strategic hold directory resolves outside its assigned lane")
    directory.mkdir(parents=True, exist_ok=True)
    for filename, value in records.items():
        try:
            with (directory / filename).open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            continue


def initial_history():
    return {"signals": {}, "resolved": [], "versions": {}, "closed_stages": [],
            "stages_with_win": [], "version_streak": 0, "stage_streak": 0,
            "review_streak": 0, "review_ids": [], "resources": [],
            "last_closeout": None, "zero_win_active": False, "resumes": {},
            "thresholds": {"version": 5, "stage": 2, "review": 2}}


def threshold_crossed(history, name, previous):
    return previous < history["thresholds"][name] <= history[name + "_streak"]


def review_checkpoint(history, rules):
    for name, gap, rule in (("version", 5, "R1"), ("stage", 2, "R1"), ("review", 2, "R5")):
        streak = history[name + "_streak"]
        if rule in rules and streak >= history["thresholds"][name]:
            history["thresholds"][name] = streak + gap


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def endpoint_result(endpoint):
    if not fields(endpoint, {"net", "interval", "win_rate", "guardrails", "evidence"}):
        raise ValueError("endpoint measurement must report net, interval, strong-baseline win rate and guardrails")
    net, interval, win_rate = endpoint["net"], endpoint["interval"], endpoint["win_rate"]
    if (not number(net) or not isinstance(interval, list) or len(interval) != 2
            or not all(number(x) for x in interval) or interval[0] > interval[1]
            or not number(win_rate) or not 0 <= win_rate <= 1
            or type(endpoint["guardrails"]) is not bool or not reference_list(endpoint["evidence"])):
        raise ValueError("invalid strong-baseline endpoint measurement")
    return net > 0 and interval[0] > 0 and win_rate > 0 and endpoint["guardrails"]


def record_version(history, row, event, subject=None):
    if (not fields(row, {"version", "kind", "stage", "stage_complete", "endpoint",
                         "proxy_improved", "oracle_gain_pct", "online_delta", "evidence"})
            or not text(row["version"]) or not re.fullmatch(r"v[1-9]\d*", row["version"])
            or row["kind"] not in ("research", "auxiliary", "archive", "not_run", "infrastructure")
            or type(row["stage_complete"]) is not bool or type(row["proxy_improved"]) is not bool
            or not reference_list(row["evidence"])
            or any(row[key] is not None and not number(row[key]) for key in ("oracle_gain_pct", "online_delta"))):
        raise ValueError("invalid version, stage, or strategic measurement")
    if row["kind"] != "research":
        if row["stage_complete"]:
            raise ValueError("only a research version can close a research stage")
        return []

    version, stage, endpoint = row["version"], row["stage"], row["endpoint"]
    if version in history["versions"] or not identifier(stage) or stage in history["closed_stages"]:
        raise ValueError("research versions and closed stages cannot be recounted or renamed in history")
    history["versions"][version] = event
    previous_version, previous_stage = history["version_streak"], history["stage_streak"]
    win = endpoint is not None and endpoint_result(endpoint)
    if win:
        history["version_streak"] = history["stage_streak"] = 0
        history["thresholds"].update(version=5, stage=2)
        if subject is not None:
            history["resumes"].pop(research_key(subject), None)
        if stage not in history["stages_with_win"]:
            history["stages_with_win"].append(stage)
    else:
        history["version_streak"] += 1
    if row["stage_complete"]:
        history["closed_stages"].append(stage)
        if stage not in history["stages_with_win"]:
            history["stage_streak"] += 1
    evidence = row["evidence"] + ([] if endpoint is None else endpoint["evidence"])
    red = []
    zero = endpoint is not None and endpoint["win_rate"] == 0
    if ((zero and not history["zero_win_active"]) or threshold_crossed(history, "version", previous_version)
            or threshold_crossed(history, "stage", previous_stage)):
        red.append(signal("R1", f"{event}/{version}: strong baseline or cumulative endpoint threshold", evidence))
    if endpoint is not None:
        history["zero_win_active"] = zero
    if row["proxy_improved"] and endpoint is not None and (
            endpoint["net"] <= 0 or endpoint["interval"][0] <= 0 <= endpoint["interval"][1]):
        red.append(signal("R2", f"{event}/{version}: proxy improved without reliable endpoint gain", evidence))
    if (row["oracle_gain_pct"] is not None and row["oracle_gain_pct"] >= 15
            and row["online_delta"] is not None and row["online_delta"] < 0):
        red.append(signal("R4", f"{event}/{version}: oracle gain with online degradation", evidence))
    return red


def record_reviews(history, reviews, event):
    red = []
    if not isinstance(reviews, list):
        raise ValueError("structural reviews must be a list")
    for review in reviews:
        if (not fields(review, {"id", "verdict", "structural", "evidence"})
                or not identifier(review["id"]) or review["id"] in history["review_ids"]
                or review["verdict"] not in ("reject", "weak_reject", "other")
                or type(review["structural"]) is not bool or not reference_list(review["evidence"])):
            raise ValueError("invalid or repeated structural review")
        history["review_ids"].append(review["id"])
        if review["structural"] and review["verdict"] in {"reject", "weak_reject"}:
            previous = history["review_streak"]
            history["review_streak"] += 1
            if threshold_crossed(history, "review", previous):
                red.append(signal("R5", f"{event}/{review['id']}: consecutive structural rejections",
                                  review["evidence"]))
        elif review["structural"]:
            history["review_streak"] = 0
            history["thresholds"]["review"] = 2
    return red


def advance_history(strategy, accepted, acceptance, digest_expected):
    closeout = strategy["closeout"]
    if accepted is None:
        if closeout is not None:
            raise ValueError("strategy closeout must identify a real previous accepted batch")
        return initial_history()
    event, prepare = accepted
    prior = prepare.get("strategy")
    history = initial_history() if prior is None else json.loads(json.dumps(prior["history"]))
    if (not fields(closeout, {"event", "acceptance_sha256", "dimensions", "versions",
                              "reviews", "resources", "goal_shift", "evidence"})
            or closeout["event"] != event or closeout["acceptance_sha256"] != digest_expected
            or not reference_list(closeout["evidence"]) or not isinstance(closeout["versions"], list)
            or not description(closeout["resources"], {"used", "excluded"})
            or not fields(closeout["dimensions"], RESULTS)):
        raise ValueError("three-dimensional strategy closeout must match the previous accepted batch")
    for entry in closeout["dimensions"].values():
        if (not fields(entry, {"judgment", "evidence"}) or not text(entry["judgment"])
                or not reference_list(entry["evidence"])):
            raise ValueError("strategy closeout dimensions each require judgment and evidence")

    if acceptance and prior is not None:
        paths = prepare["science"]["paths"]
        research_done = any(paths[key]["kind"] == "research" and outcome["impact"] != "not_run"
                            for key, outcome in acceptance["paths"].items())
        if research_done and not any(isinstance(row, dict) and row.get("kind") == "research"
                                     for row in closeout["versions"]):
            raise ValueError("a completed research batch must account for its research versions")

    red = []
    for row in closeout["versions"]:
        red.extend(record_version(history, row, event, None if prior is None else prior["subject"]))
    red.extend(record_reviews(history, closeout["reviews"], event))
    if closeout["goal_shift"] is not None:
        red.append(signal("R3", closeout["goal_shift"], closeout["evidence"]))
    if prior is not None and any(strategy["subject"][key] != prior["subject"][key] for key in ("target", "scope")):
        red.append(signal("R3", f"{event}: reviewed research target or scope changed", closeout["evidence"]))
    if prior is not None and prior["state"] == "baseline_once":
        baseline_not_run = (
            bool(acceptance) and bool(acceptance.get("paths"))
            and all(outcome.get("impact") == "not_run" for outcome in acceptance["paths"].values())
            and not any(isinstance(row, dict) and row.get("kind") == "research" for row in closeout["versions"])
        )
        if not baseline_not_run:
            red.append(signal("R1", f"{event}: one-use numerical baseline requires a new strategic decision",
                              closeout["evidence"]))
    history["signals"].update(signal_map(red))
    history["resources"].append({"event": event, **closeout["resources"]})
    history["last_closeout"] = closeout
    return history


def triggers(root, code, strategy, history, read_object):
    active = {**history["signals"], **holds(root, code, read_object), **signal_map(strategy["signals"])}
    return {key: value for key, value in active.items() if key not in history["resolved"]}


def opportunity_checks(strategy, plan, tasks, ready):
    scheduled = {tasks[key]["opportunity_id"] for key in ready
                 if tasks[key]["purpose"] in {"mainline", "confirm", "alternative"}}
    required = {entry["id"] for entry in plan["opportunities"]
                if entry["potential"] == "high" and entry["id"] in scheduled}
    reviews = strategy["opportunities"]
    if not isinstance(reviews, dict) or not required <= reviews.keys():
        raise ValueError("scheduled high-potential opportunities require feasibility checks")
    for key, finding in reviews.items():
        if (not fields(finding, {"oracle", "visible_information", "sensitivity", "cost", "alternative",
                                "basis", "evidence"})
                or not all(text(finding[name]) for name in
                           ("oracle", "visible_information", "sensitivity", "cost", "alternative"))
                or finding["basis"] not in ("oracle_only", "online_feasible", "unknown")
                or not reference_list(finding["evidence"])):
            raise ValueError("invalid high-potential feasibility check")
        if key in required and finding["basis"] != "online_feasible":
            raise ValueError("high potential cannot advance on oracle-only or unknown feasibility")


def authorize(repo, read_object, strategy, plan, tasks, ready, active, *,
              baseline_used=False, approved_subject=None, resume_count=0, exclude_reviewers=()):
    decision = strategy["decision"]
    expected = {"state", "reason", "gates", "review", "baseline"}
    if not fields(decision, expected) or not text(decision["reason"]):
        raise ValueError("missing HUB strategic decision")
    state = decision["state"]
    if state in ("pending", "paused", "stopped"):
        raise ValueError(f"strategy {state}: {decision['reason']}")
    if state not in ("continue", "resume", "baseline_once"):
        raise ValueError("invalid strategic decision")
    if active and state == "continue":
        raise ValueError("strategic red light requires pause and independent reassessment")
    recommendation = verify_review(repo, strategy["research"], strategy["subject"], plan, read_object,
                                   exclude_reviewers=exclude_reviewers)
    if state != "continue":
        initial_baseline_once = (state == "baseline_once" and not active and recommendation == "baseline_once")
        if initial_baseline_once:
            if decision["gates"] is not None:
                if not fields(decision["gates"], GATES):
                    raise ValueError("strategic restoration requires the four feasibility gates")
                for key, gate in decision["gates"].items():
                    allowed = ("pass", "unresolved") if key == "baseline_headroom" else ("pass",)
                    if (not fields(gate, {"status", "finding", "evidence"}) or gate["status"] not in allowed
                            or not text(gate["finding"]) or not reference_list(gate["evidence"])):
                        raise ValueError(f"strategic restoration gate {key} has not passed")
            if decision["review"] is not None:
                recheck = verify_review(repo, decision["review"], strategy["subject"], plan, read_object,
                                        exclude_reviewers=exclude_reviewers)
                if recheck != "baseline_once":
                    raise ValueError("Antigravity reassessment does not authorize this strategic action")
        else:
            rules = {value["rule"] for value in active.values()}
            if not active:
                raise ValueError("strategic restoration needs specific triggers within the original user authorization")
            if "R3" in rules:
                if approved_subject is None:
                    raise ValueError("first R3 without a previously approved subject requires a formal direction decision")
                if state != "resume" or approved_subject != strategy["subject"]:
                    raise ValueError("R3 requires the original approved subject and a recorded decision to abandon the pivot")
            if state == "resume" and rules & {"R1", "R5"} and resume_count >= 2:
                raise ValueError("two prior strategic resumes without a stable win; major direction decision required")
            if not fields(decision["gates"], GATES):
                raise ValueError("strategic restoration requires the four feasibility gates")
            for key, gate in decision["gates"].items():
                allowed = ("pass", "unresolved") if state == "baseline_once" and key == "baseline_headroom" else ("pass",)
                if (not fields(gate, {"status", "finding", "evidence"}) or gate["status"] not in allowed
                        or not text(gate["finding"]) or not reference_list(gate["evidence"])):
                    raise ValueError(f"strategic restoration gate {key} has not passed")
            recheck = verify_review(repo, decision["review"], strategy["subject"], plan, read_object,
                                    trigger_hash=fingerprint(active), exclude_reviewers=exclude_reviewers)
            expected_recommendation = "baseline_once" if state == "baseline_once" else "continue"
            if recheck != expected_recommendation:
                raise ValueError("Antigravity reassessment does not authorize this strategic action")
    if state == "baseline_once":
        baseline = decision["baseline"]
        if (baseline_used or len(ready) != 1
                or not fields(baseline, {"item", "scope", "method", "cost_limit", "stop", "evidence"})
                or baseline["item"] != ready[0] or not text(baseline["scope"])
                or baseline["method"] not in {
                    "nonlearning_numerical", "baseline_empirical_probe",
                    "learning_probe", "minimal_learning_prototype",
                }
                or not text(baseline["cost_limit"]) or not text(baseline["stop"])
                or not reference_list(baseline["evidence"])
                or tasks[ready[0]]["purpose"] not in {"countercheck", "recheck"}):
            raise ValueError("one-use numerical baseline requires one bounded baseline item and an unused reservation")
    elif decision["baseline"] is not None:
        raise ValueError("baseline reservation is only available in baseline_once")
    if any(strategy["subject"]["comparator"] not in tasks[item]["control"]
           for item in ready if tasks[item]["purpose"] in {"mainline", "alternative", "confirm"}):
        raise ValueError("research item is missing the reviewed strong comparator")
    if recommendation == "baseline_once" and state != "baseline_once":
        raise ValueError("Antigravity authorized only the one-use numerical baseline")
    opportunity_checks(strategy, plan, tasks, ready)
    return state
