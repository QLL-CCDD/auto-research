"""Scientific decision fields and carryover for the existing plan gate."""

import hashlib
import re
import unicodedata

import legacy_handoff


PLAN_FIELDS = {"hypothesis_id", "original_endpoint", "stage", "value",
               "previous_acceptance", "opportunities", "independent_feedback"}
TASK_FIELDS = {"purpose", "evidence_target", "opportunity_id", "path_id",
               "path_basis", "decisions", "followup"}
FOLLOWUPS = {"alternative", "countercheck", "recheck", "correction"}
PURPOSES = FOLLOWUPS | {"mainline", "confirm", "auxiliary", "writing_evidence"}
ACTIONS = {"continue", "advance", "switch", "stop", "hold", "review"}
FAILURE_SCOPES = {"none", "implementation", "information", "mechanism", "cost",
                  "generalization", "evidence", "infrastructure"}
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")
DIGEST = re.compile(r"[a-f0-9]{64}\Z")


def text(value):
    return isinstance(value, str) and bool(value.strip())


def reference_list(value):
    return isinstance(value, list) and bool(value) and all(text(entry) for entry in value)


def fields(value, names):
    return isinstance(value, dict) and value.keys() == names


def description(value, names):
    return fields(value, names) and all(text(entry) for entry in value.values())


def identifier(value):
    return isinstance(value, str) and bool(ID.fullmatch(value))


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def event_key(code, value):
    return re.fullmatch(code + r"-v\d+-[a-f0-9]{16}(?:-resume-[\w-]+)?", value)


def research_task(task):
    return task["purpose"] not in {"auxiliary", "writing_evidence"}


def opportunities(entries):
    if not isinstance(entries, list):
        raise ValueError("opportunities must be a list")
    indexed = {}
    claims = set()
    for entry in entries:
        if (not fields(entry, {"id", "claim", "potential", "state", "revisit", "review", "deferred_reason"})
                or not identifier(entry["id"]) or entry["id"] in indexed
                or not text(entry["claim"]) or not text(entry["revisit"])
                or entry["potential"] not in ("high", "regular")
                or entry["state"] not in ("open", "parked", "stopped")
                or (entry["deferred_reason"] is not None and not text(entry["deferred_reason"]))):
            raise ValueError("invalid or duplicate opportunity")
        review = entry["review"]
        if review is not None and (
                not fields(review, {"reason", "negated_scope", "residual_value", "alternative", "evidence"})
                or not all(text(review[key]) for key in ("reason", "negated_scope", "residual_value", "alternative"))
                or not reference_list(review["evidence"])):
            raise ValueError("invalid opportunity review")
        if entry["potential"] == "high" and entry["state"] != "open" and review is None:
            raise ValueError("parking or stopping a high-potential opportunity requires review")
        claim = normalized(entry["claim"])
        if claim in claims:
            raise ValueError("duplicate opportunity claim")
        claims.add(claim)
        indexed[entry["id"]] = entry
    return indexed


def validate_feedback(feedback):
    if not fields(feedback, {"opinions", "no_opinion_reason"}) or not isinstance(feedback["opinions"], list):
        raise ValueError("invalid independent feedback")
    opinions = feedback["opinions"]
    if opinions:
        if feedback["no_opinion_reason"] is not None or any(
                not fields(entry, {"evidence", "disposition", "rationale"})
                or not reference_list(entry["evidence"])
                or entry["disposition"] not in ("adopted", "declined", "partial")
                or not text(entry["rationale"]) for entry in opinions):
            raise ValueError("independent opinions require evidence, disposition, and rationale")
    elif not text(feedback["no_opinion_reason"]):
        raise ValueError("missing reason for no available independent feedback")


def validate(plan, tasks):
    value = plan["value"]
    previous = plan["previous_acceptance"]
    if (not identifier(plan["hypothesis_id"]) or not text(plan["original_endpoint"])
            or plan["stage"] not in ("exploration", "confirmation", "writing")
            or not fields(value, {"upside", "cost", "alternative", "why_now"})
            or not description(value["upside"], {"source", "unit"})
            or not all(text(value[name]) for name in ("cost", "alternative", "why_now"))
            or (previous is not None and (
                not description(previous, {"event", "sha256"})
                or not DIGEST.fullmatch(previous["sha256"])))):
        raise ValueError("invalid scientific plan fields")

    validate_feedback(plan["independent_feedback"])
    indexed = opportunities(plan["opportunities"])
    for task in tasks.values():
        purpose = task["purpose"]
        if (not text(purpose) or purpose not in PURPOSES or not text(task["evidence_target"])
                or not identifier(task["path_id"]) or not text(task["path_basis"])
                or not identifier(task["opportunity_id"]) or task["opportunity_id"] not in indexed
                or (task["status"] in {"ready", "pending"}
                    and indexed[task["opportunity_id"]]["state"] != "open")
                or (purpose == "writing_evidence") != (plan["stage"] == "writing")
                or (purpose == "confirm" and plan["stage"] != "confirmation")):
            raise ValueError("invalid task purpose, stage, opportunity, path, or evidence target")
        decisions = task["decisions"]
        if (not fields(decisions, {"support", "refute", "unresolved"})
                or any(not description(result, {"action", "judgment"})
                       or result["action"] not in ACTIONS for result in decisions.values())):
            raise ValueError("each outcome requires an action and a judgment")
        support, refute = decisions["support"], decisions["refute"]
        if support["action"] == refute["action"] and (
                support["action"] == "continue"
                or normalized(support["judgment"]) == normalized(refute["judgment"])):
            raise ValueError("support and refutation cannot leave the same decision")
        followup = task["followup"]
        if followup is not None and (purpose not in FOLLOWUPS
                or not fields(followup, {"diff_from_stopped_path", "new_evidence_ref"})
                or not text(followup["diff_from_stopped_path"])
                or not reference_list(followup["new_evidence_ref"])):
            raise ValueError("invalid distinct follow-up reason or evidence reference")


def read_acceptance(directory, read_object, plan, event, prepare):
    pointer = plan["previous_acceptance"]
    if pointer is None or pointer["event"] != event:
        raise ValueError("previous_acceptance must identify the latest accepted lane plan")
    if not event_key(plan["code"], event):
        raise ValueError("invalid acceptance event key")
    path = directory / f"{event}.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pointer["sha256"]:
        raise ValueError("acceptance file differs from the signed digest")
    record = read_object(raw)
    legacy = "science" not in prepare
    expected = {"schema_version", "code", "event", "plan_id", "plan_stable_sha256", "generation",
                "hub", "evidence", "opportunities", "paths"}
    original_hub = record.get("hub") if legacy else prepare["science"]["hub"]
    original_generation = None if legacy else prepare["science"].get("generation")
    if not legacy and not text(original_generation):
        raise ValueError("prior v2 delivery does not record its generation")
    if record.get("hub") != original_hub:
        expected.add("handoff_evidence")
    if (not fields(record, expected | ({"migration"} if legacy else set()))
            or type(record["schema_version"]) is not int or record["schema_version"] != 1
            or (record["code"], record["event"], record["plan_id"], record["plan_stable_sha256"])
            != (plan["code"], event, prepare["plan_id"], prepare["plan_stable_sha256"])
            or record["generation"] != original_generation
            or not text(record["hub"]) or not reference_list(record["evidence"])
            or ("handoff_evidence" in expected and not reference_list(record["handoff_evidence"]))):
        raise ValueError("acceptance does not match the prior delivery and generation or lacks HUB handoff evidence")
    if legacy and (record["paths"] != {} or not description(record["migration"], {"source", "limits"})):
        raise ValueError("legacy migration requires source and limits, with no inferred path counters")
    if legacy:
        legacy_handoff.verify(directory.parent.parent.resolve(), read_object, plan, event,
                              pointer["sha256"], record["hub"])
    return record


def carry_results(previous, outcomes):
    if not fields(outcomes, set(previous["batch_paths"])):
        raise ValueError("acceptance paths must cover the delivered batch")
    paths = {key: dict(value) for key, value in previous["paths"].items()}
    progress = {key: dict(value) for key, value in previous["opportunity_progress"].items()}
    impacts = {}
    for path_id, result in outcomes.items():
        if (not fields(result, {"impact", "failure_scope", "judgment", "evidence"})
                or result["impact"] not in ("changed", "unchanged", "not_run")
                or not text(result["failure_scope"]) or result["failure_scope"] not in FAILURE_SCOPES
                or not text(result["judgment"]) or not reference_list(result["evidence"])):
            raise ValueError("invalid acceptance result")
        if result["impact"] == "changed":
            paths[path_id]["no_increment"] = 0
        elif result["impact"] == "unchanged":
            paths[path_id]["no_increment"] += 1
        path = paths[path_id]
        if path["kind"] == "research":
            impacts.setdefault(path["opportunity_id"], set()).add(result["impact"])
    for opportunity, values in impacts.items():
        if "changed" in values:
            progress[opportunity]["no_increment"] = 0
        elif "unchanged" in values:
            progress[opportunity]["no_increment"] += 1
    return paths, progress


CARRYOVER_LOCKED_FIELDS = ("claim", "potential", "state", "review")


def merge_acceptance_opportunities(prior_entries, discovered_entries):
    """Merge prior and acceptance opportunities, allowing verbatim carryover of locked fields."""
    carried = opportunities(prior_entries)
    discovered = opportunities(discovered_entries)
    for key, item in discovered.items():
        if key in carried:
            old = carried[key]
            if any(item[field] != old[field] for field in CARRYOVER_LOCKED_FIELDS):
                raise ValueError("acceptance opportunities must use new stable IDs")
            continue
        carried[key] = item
    return carried


def admit(plan, tasks, ready, accepted, directory, read_object):
    """Build receipt metadata from the accepted batch and the signed successor."""
    indexed = opportunities(plan["opportunities"])
    carried, paths, progress = {}, {}, {}
    if accepted is None:
        if plan["previous_acceptance"] is not None:
            raise ValueError("no tracked lane delivery for previous_acceptance")
    else:
        event, prepare = accepted
        record = read_acceptance(directory, read_object, plan, event, prepare)
        if "science" in prepare:
            prior = prepare["science"]
            if any(plan[name] != prior[name] for name in ("hypothesis_id", "original_endpoint")):
                raise ValueError("original endpoint or stable hypothesis ID changed")
            carried = merge_acceptance_opportunities(prior["opportunities"], record["opportunities"])
            paths, progress = carry_results(prior, record["paths"])
        else:
            carried = opportunities(record["opportunities"])

    for key, old in carried.items():
        if key not in indexed or indexed[key]["claim"] != old["claim"]:
            raise ValueError(f"carried opportunity {key} is missing or its claim changed")
        new = indexed[key]
        history = progress.setdefault(key, {"ever_high": old["potential"] == "high", "no_increment": 0})
        downgrade = old["potential"] == "high" and new["potential"] != "high"
        park_or_stop = new["state"] != "open" and new["state"] != old["state"]
        if history["ever_high"] and (downgrade or park_or_stop):
            if new["review"] is None or new["review"] == old["review"]:
                raise ValueError(f"high-potential opportunity {key} requires a new review")

    signing_tasks = [tasks[item] for item in ready]
    if plan["stage"] == "confirmation" and not any(task["purpose"] == "confirm" for task in signing_tasks):
        raise ValueError("confirmation requires an executable confirm item")
    scheduled = {task["opportunity_id"] for task in signing_tasks if research_task(task)}
    for key, entry in indexed.items():
        history = progress.setdefault(key, {"ever_high": False, "no_increment": 0})
        history["ever_high"] |= entry["potential"] == "high"
        if (entry["potential"], entry["state"]) == ("high", "open") and key not in scheduled:
            if not text(entry["deferred_reason"]):
                raise ValueError(f"high-potential opportunity {key} needs a reason for no research item this batch")

    batch = {}
    known_paths = {key: dict(value) for key, value in paths.items()}
    live_tasks = [task for task in tasks.values() if task["status"] in {"ready", "pending"}]
    for task in live_tasks:
        path_id = task["path_id"]
        opportunity = task["opportunity_id"]
        kind = "research" if research_task(task) else task["purpose"]
        route = {"opportunity_id": opportunity, "path_basis": normalized(task["path_basis"]), "kind": kind}
        old = paths.get(path_id)
        if old is not None:
            if any(old[name] != entry for name, entry in route.items()):
                raise ValueError(f"path {path_id} must retain its opportunity, basis, and research role")
            if old["no_increment"] >= 2:
                raise ValueError(f"path {path_id} did not change judgment in two batches")
        else:
            if any(entry["path_basis"] == route["path_basis"] for entry in paths.values()):
                raise ValueError(f"path {path_id} renames an existing path")
            paths[path_id] = dict(route, no_increment=0, followup_refs=[])
        related = [entry for entry in known_paths.values()
                   if entry["opportunity_id"] == opportunity and entry["kind"] == "research"]
        needs_followup = (progress[opportunity]["no_increment"] >= 2
                          or (path_id not in known_paths and any(entry["no_increment"] >= 2 for entry in related)))
        followup = task["followup"]
        refs = set() if followup is None else {normalized(ref) for ref in followup["new_evidence_ref"]}
        if kind == "research" and needs_followup:
            if followup is None:
                raise ValueError(f"research for {opportunity} requires a distinct follow-up and new evidence")
            basis = normalized(followup["diff_from_stopped_path"])
            used = {reference for entry in related for reference in entry["followup_refs"]}
            if basis == route["path_basis"] or not refs - used:
                raise ValueError(f"follow-up for {opportunity} repeats its basis or prior follow-up evidence")
        if task["id"] in ready:
            batch[path_id] = None
            if refs:
                paths[path_id]["followup_refs"] = sorted(set(paths[path_id]["followup_refs"]) | refs)

    return {"hub": plan["hub"], "generation": plan["generation"], "hypothesis_id": plan["hypothesis_id"],
            "original_endpoint": plan["original_endpoint"], "opportunities": plan["opportunities"],
            "opportunity_progress": progress,
            "paths": {name: path for name, path in paths.items() if name in known_paths or name in batch},
            "batch_paths": list(batch), "authorized_items": ready}
