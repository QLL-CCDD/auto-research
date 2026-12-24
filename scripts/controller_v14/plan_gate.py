"""Check a HUB plan or record the one-time start of an accepted item."""
import argparse
from datetime import datetime
from graphlib import TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import re

import continuity
import plan_science
import plan_strategy
from plan_science import text


PLAN_FIELDS = {"plan_id", "code", "generation", "hub", "owner", "evidence_key",
               "idea", "hypothesis", "evidence_gap", "idea_change"}
TASK_FIELDS = {"id", "status", "actor", "objective", "control", "fair_inputs",
               "independent_denominator", "budget", "criteria", "falsifier", "branch", "stop"}
STATUSES = {"pending", "ready", "done", "stopped"}
STOP_MARKER = re.compile(r"(?:^|[\s|｜])接续[｜|](收束|停令|暂停|冻结|归档)(?=[｜|]|\s|$)")


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field: {name}")
        result[name] = value
    return result


def read_object(raw):
    value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_fields)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def validate_plan(plan):
    expected = PLAN_FIELDS | {"schema_version", "tasks"}
    schema = plan.get("schema_version")
    if schema == 2:
        expected |= plan_science.PLAN_FIELDS
    if (plan.keys() != expected or type(schema) is not int or schema not in (1, 2)
            or not all(text(plan[name]) for name in PLAN_FIELDS)):
        raise ValueError("invalid plan fields or schema_version")
    if plan["idea_change"] != "none":
        raise ValueError("Idea change requires the existing review and user approval")

    if not isinstance(plan["tasks"], list) or not plan["tasks"]:
        raise ValueError("plan has no tasks")
    required = TASK_FIELDS if schema == 1 else TASK_FIELDS - {"branch"}
    expected_task = required | {"prerequisites", "deliverables"}
    if schema == 2:
        expected_task |= plan_science.TASK_FIELDS
    tasks = {}
    for task in plan["tasks"]:
        if (not isinstance(task, dict) or task.keys() != expected_task
                or not all(text(task[name]) for name in required)
                or task["status"] not in STATUSES or task["actor"] != "lane_owner"
                or not isinstance(task["deliverables"], list) or not task["deliverables"]
                or not all(text(entry) for entry in task["deliverables"])
                or not isinstance(task["prerequisites"], list)
                or not all(text(entry) for entry in task["prerequisites"])):
            raise ValueError("invalid task fields, status, actor, or list")
        if task["id"] in tasks:
            raise ValueError("duplicate task ID")
        tasks[task["id"]] = task
    dependencies = {name: task["prerequisites"] for name, task in tasks.items()}
    for entries in dependencies.values():
        if len(entries) != len(set(entries)) or not tasks.keys() >= set(entries):
            raise ValueError("invalid prerequisites")
    TopologicalSorter(dependencies).prepare()
    if schema == 2:
        plan_science.validate(plan, tasks)
    return tasks


def stable_sha256(plan):
    """Only the HUB's task-status updates can keep an accepted plan current."""
    stable = dict(plan, tasks=[{k: v for k, v in task.items() if k != "status"}
                               for task in plan["tasks"]])
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def check_binding(pulse, code):
    binding = read_object((pulse.M / "bindings.json").read_bytes())
    generation = read_object((pulse.M / "renewal_20261219" / "generation.json").read_bytes())
    owners = {lane: data["id"] for lane, data in binding["lanes"].items()}
    if (binding != pulse.B or binding["state"] != "active" or generation["state"] != "active"
            or set(owners) != continuity.CODES or not all(text(owner) for owner in owners.values())
            or len(set(owners.values())) != len(owners)
            or owners != generation["lanes"]
            or any(not text(binding[field]) or binding[field] != generation[field]
                   for field in ("controller", "heartbeat", "generation"))
            or binding["controller"] in owners.values()
            or binding["lanes"][code]["state"] != "active"):
        raise ValueError("inactive or conflicting generation, HUB, or lane binding")
    return binding, owners[code]


def check_progress(root, evidence_key):
    version = evidence_key.split("-")[1]
    folders = [folder for folder in root.iterdir()
               if re.fullmatch(version + r"(?:[_-].+)?", folder.name) and folder.is_dir()]
    if not folders:
        raise ValueError("current evidence folders unavailable")
    for folder in folders:
        progress = (folder / "progress.md").read_text(encoding="utf-8-sig")
        if not progress.strip():
            raise ValueError(f"{folder.name} progress is empty")
        if STOP_MARKER.search("\n" + progress):
            raise ValueError(f"{folder.name} has a stop or closeout marker")


def delivery_states(rows, code):
    states = {}
    for row in rows:
        if row["code"] != code:
            continue
        event_key = row["key"]
        if row["action"] == "prepare":
            states.pop(event_key, None)
            states[event_key] = row, row
        elif event_key in states:
            states[event_key] = states[event_key][0], row
    return states


def check_delivery(rows, plan, stable, event, item):
    """Resolve the existing delivery ledger without changing its state."""
    states = delivery_states(rows, plan["code"])
    for key in reversed(states):
        prepare, latest = states[key]
        status = latest["action"]
        if status == "unsent":
            continue
        science = prepare.get("science", {})
        if (status == "accepted" and (event is None or event == key)
                and plan_science.event_key(plan["code"], key)
                and key.split("-resume-", 1)[0] == plan["evidence_key"]
                and prepare["owner"] == latest["owner"] == plan["owner"]
                and science.get("generation") == plan["generation"]
                and prepare.get("plan_id") == plan["plan_id"]
                and prepare.get("plan_stable_sha256") == stable):
            if item not in science.get("authorized_items", []):
                raise ValueError("item was not authorized in the delivered batch")
            return key, prepare
        break
    raise ValueError("latest accepted lane delivery does not match this plan, owner, generation, and event")


def latest_accepted(states):
    for key in reversed(states):
        prepare, latest = states[key]
        if (latest["action"] == "accepted" and text(prepare.get("plan_id"))
                and all(isinstance(prepare.get(field), str) and plan_science.DIGEST.fullmatch(prepare[field])
                        for field in ("plan_sha256", "plan_stable_sha256"))):
            return key, prepare
    return None


def start_path(pulse, event, item):
    digest = hashlib.sha256(item.encode("utf-8")).hexdigest()
    return pulse.M / "plans" / "starts" / event / f"{digest}.json"


def acceptance_path(pulse, event):
    return pulse.M / "plans" / "acceptance" / f"{event}.json"


def strategy_history(pulse, plan, strategy, accepted):
    acceptance, checksum = None, None
    if accepted is not None:
        acceptance = plan_science.read_acceptance(
            pulse.M / "plans" / "acceptance", read_object, plan, *accepted)
        checksum = plan["previous_acceptance"]["sha256"]
    return plan_strategy.advance_history(strategy, accepted, acceptance, checksum)


def check_strategy(pulse, plan, tasks, ready, lane_rows, accepted=None, delivered=None, repository=None,
                   exclude_reviewers=(), strategy_file=None):
    strategy, checksum = plan_strategy.read_strategy(pulse.M, plan, read_object, strategy_file)
    code = plan["code"]
    if plan_strategy.stopped(pulse.M, code):
        raise ValueError("lane has a recorded strategic stop")
    if delivered is None:
        history = strategy_history(pulse, plan, strategy, accepted)
    else:
        frozen = delivered.get("strategy")
        if frozen is None:
            raise ValueError("delivery predates the signed strategy gate; reconcile and issue a fresh plan")
        history = frozen["history"]
    active = plan_strategy.triggers(pulse.M, code, strategy, history, read_object)
    if delivered is not None:
        if set(active) - frozen["triggers"].keys():
            raise ValueError("new strategic red light after delivery; pause and reassess")
        if checksum != frozen["sha256"]:
            raise ValueError("strategy changed after delivery; reconcile and issue a fresh plan")
        active = frozen["triggers"]
    def _baseline_consumed(row):
        if row["action"] != "prepare" or row.get("strategy", {}).get("state") != "baseline_once":
            return False
        event_name = row.get("key")
        if event_name:
            acc_path = pulse.M / "plans" / "acceptance" / f"{event_name}.json"
            if acc_path.is_file():
                acc = read_object(acc_path.read_bytes())
                paths = acc.get("paths")
                if isinstance(paths, dict) and paths and all(
                        isinstance(outcome, dict) and outcome.get("impact") == "not_run"
                        for outcome in paths.values()):
                    return False
        return True

    baseline_used = delivered is None and any(_baseline_consumed(row) for row in lane_rows)
    previous = accepted[1].get("strategy") if accepted is not None else None
    approved_subject = (delivered["strategy"]["approved_subject"] if delivered is not None
                        else previous["subject"] if previous is not None else None)
    research_key = plan_strategy.research_key(strategy["subject"])
    resume_count = (frozen["resume_count"] if delivered is not None
                    else history["resumes"].get(research_key, 0))
    from controller_paths import find_repo_root
    state = plan_strategy.authorize(repository or find_repo_root(pulse.M), read_object, strategy, plan, tasks,
                                    ready, active, baseline_used=baseline_used, approved_subject=approved_subject,
                                    resume_count=resume_count, exclude_reviewers=exclude_reviewers)
    if delivered is not None:
        return frozen
    history["signals"].update(active)
    if state == "resume":
        history["resolved"] = sorted(set(history["resolved"]) | active.keys())
        rules = {trigger["rule"] for trigger in active.values()}
        plan_strategy.review_checkpoint(history, rules)
        if rules & {"R1", "R5"}:
            history["resumes"][research_key] = resume_count + 1
    return {"sha256": checksum, "subject": strategy["subject"], "state": state,
            "triggers": active, "history": history, "approved_subject": approved_subject, "resume_count": resume_count}


def strategic_status(pulse, code, *, plan_file=None, strategy_file=None, hold=False):
    result = {"ok": False, "code": code}
    try:
        root = pulse.M
        for path in (plan_file, strategy_file):
            if path is not None and not path.resolve().is_relative_to(root.resolve() / "plans"):
                raise ValueError("strategy diagnostics accepts drafts only within plans")
        path = plan_file or root / "plans" / "current" / f"{code}.json"
        plan = read_object(path.read_bytes())
        if plan["code"] != code or plan["schema_version"] != 2:
            raise ValueError("strategy diagnostics requires a v2 plan for this lane")
        strategy, checksum = plan_strategy.read_strategy(root, plan, read_object, strategy_file)
        result.update(subject=strategy["subject"], subject_sha256=plan_strategy.fingerprint(strategy["subject"]),
                      strategy_sha256=checksum)
        accepted = latest_accepted(delivery_states(list(pulse.receipts()), code))
        if accepted is not None and accepted[1]["plan_id"] == plan["plan_id"]:
            history = accepted[1].get("strategy", {}).get("history", plan_strategy.initial_history())
        else:
            history = strategy_history(pulse, plan, strategy, accepted)
        active = plan_strategy.triggers(root, code, strategy, history, read_object)
        result.update(triggers=active, trigger_sha256=plan_strategy.fingerprint(active),
                      stopped=plan_strategy.stopped(root, code), decision=strategy["decision"]["state"],
                      version_streak=history["version_streak"], stage_streak=history["stage_streak"])
        if hold:
            if plan_file is not None or strategy_file is not None:
                raise ValueError("recording strategic holds requires the current plan and strategy")
            binding, _ = check_binding(pulse, code)
            if (plan["hub"], plan["generation"]) != (binding["controller"], binding["generation"]):
                raise ValueError("only the active HUB strategy can record a hold")
            stop_reason = strategy["decision"]["reason"] if result["decision"] == "stopped" else None
            plan_strategy.persist_holds(root, code, active, stop_reason)
            result["stopped"] = plan_strategy.stopped(root, code)
        result["ok"] = True
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        result["reason"] = str(exc)
    return result


def check(pulse, code, *, key=None, item=None, event=None, live_key=None, rows=None):
    """Return a JSON-compatible decision. Success is scoped to the selected task."""
    if code not in continuity.CODES or (event is not None and item is None):
        return {"ok": False, "reason": "invalid lane or --event without --item"}
    path = pulse.M / "plans" / "current" / f"{code}.json"
    result = {"ok": False, "code": code, "path": str(path)}
    try:
        binding, owner = check_binding(pulse, code)
        root = pulse.D / ("A2R-" + code)
        hold = pulse.AUTO_HOLD.get(code)
        if code == "PRE" and not hold:
            hold = pulse.pre_hold(binding["lanes"][code], root)
        if hold:
            raise ValueError(hold)

        raw = path.read_bytes()
        plan = read_object(raw)
        tasks = validate_plan(plan)
        result["plan_id"] = plan["plan_id"]
        if plan["schema_version"] == 1:
            raise ValueError("schema v1 is retained only for reconciliation on the original delivery")
        if (plan["code"] != code or plan["idea"] != "A2R-" + code
                or (plan["generation"], plan["hub"], plan["owner"]) != (
                    binding["generation"], binding["controller"], owner)):
            raise ValueError("plan lane, original Idea, generation, HUB, or owner mismatch")
        if not re.fullmatch(code + r"-v\d+-[a-f0-9]{16}", plan["evidence_key"]):
            raise ValueError("invalid plan evidence_key")
        current = live_key if live_key is not None else pulse.snapshot(code)[0]
        if not re.fullmatch(code + r"-v\d+-[a-f0-9]{16}", current):
            raise ValueError("invalid current evidence key")
        if key is not None and key != current:
            raise ValueError("provided evidence key differs from current evidence")
        check_progress(root, current)

        stable = stable_sha256(plan)
        rows = list(pulse.receipts()) if rows is None else rows
        lane_rows = [row for row in rows if row["code"] == code]
        accepted, delivered = None, None
        if item is None:
            if plan["evidence_key"] != current:
                raise ValueError("first delivery requires the current evidence key")
            prior = {row["key"]: row["action"] for row in lane_rows}
            if any(row.get("plan_id") == plan["plan_id"] and prior[row["key"]] != "unsent"
                   for row in lane_rows):
                raise ValueError("plan already has a delivery; check the original event")
            if set(prior.values()) & {"prepare", "sent"}:
                raise ValueError("unresolved lane delivery; reconcile the original event")
        else:
            event, delivered = check_delivery(lane_rows, plan, stable, event, item)
            if os.path.lexists(acceptance_path(pulse, event)):
                raise ValueError("batch already has an acceptance record")
            if os.path.lexists(start_path(pulse, event, item)):
                raise ValueError("item already has a start record")
            result.update(event=event, generation=plan["generation"], owner=owner)
        ready = [name for name, task in tasks.items()
                 if (item is None or name == item) and task["status"] == "ready"
                 and all(tasks[dep]["status"] == "done" for dep in task["prerequisites"])]
        if not ready:
            raise ValueError("no executable task; check task status, prerequisites, and stop conditions")
        if item is None:
            accepted = latest_accepted(delivery_states(lane_rows, code))
            result["science"] = plan_science.admit(plan, tasks, ready, accepted,
                                                  pulse.M / "plans" / "acceptance", read_object)
        strategy = check_strategy(pulse, plan, tasks, ready, lane_rows, accepted, delivered)
        if item is None:
            result["strategy"] = strategy
        else:
            result["strategy_sha256"] = strategy["sha256"]
        result.update(ok=True, plan_sha256=hashlib.sha256(raw).hexdigest(),
                      plan_stable_sha256=stable, tasks=ready, evidence_key=current)
    except FileNotFoundError as exc:
        result["reason"] = "current plan missing" if exc.filename == str(path) else str(exc)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result["reason"] = str(exc)
    return result


def start(pulse, code, *, key=None, item=None, event=None):
    """Reserve a task exactly once without launching a process."""
    if not text(item) or not text(event):
        return {"ok": False, "code": code, "reason": "start requires --item and --event"}
    result = check(pulse, code, key=key, item=item, event=event)
    if not result["ok"]:
        return result
    path = start_path(pulse, event, item)
    record = {name: result[name] for name in
              ("code", "event", "plan_id", "plan_stable_sha256", "generation", "owner", "strategy_sha256")}
    record.update(item=item, time=datetime.now().astimezone().isoformat(timespec="seconds"))
    try:
        if path.resolve() != pulse.M.resolve() / "plans" / "starts" / event / path.name:
            raise ValueError("start path resolves outside its assigned item location")
        if os.path.lexists(acceptance_path(pulse, event)):
            raise ValueError("batch already has an acceptance record")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if os.path.lexists(acceptance_path(pulse, event)):
            raise ValueError("batch already has an acceptance record")
        confirm_start_strategy(pulse, code, event, item, result)
        result["start_path"] = str(path)
    except FileExistsError:
        result.update(ok=False, reason="item already has a start record")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result.update(ok=False, reason=str(exc))
    return result


def confirm_start_strategy(pulse, code, event, item, result):
    plan = read_object((pulse.M / "plans" / "current" / f"{code}.json").read_bytes())
    binding, owner = check_binding(pulse, code)
    if (stable_sha256(plan) != result["plan_stable_sha256"]
            or (binding["generation"], owner) != (result["generation"], result["owner"])):
        raise ValueError("plan or binding changed during start reservation")
    _, prepare = check_delivery(list(pulse.receipts()), plan, result["plan_stable_sha256"], event, item)
    frozen = prepare["strategy"]
    strategy, checksum = plan_strategy.read_strategy(pulse.M, plan, read_object)
    active = plan_strategy.triggers(pulse.M, code, strategy, frozen["history"], read_object)
    if (plan_strategy.stopped(pulse.M, code) or set(active) - frozen["triggers"].keys()
            or checksum != result["strategy_sha256"]):
        raise ValueError("strategic hold, stop, or strategy change during start reservation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "start", "strategy", "hold"])
    parser.add_argument("code", choices=sorted(continuity.CODES))
    parser.add_argument("--key", help="expected current base evidence key")
    parser.add_argument("--item", help="task ID in an already delivered plan")
    parser.add_argument("--event", help="full event key received in the existing delivery")
    parser.add_argument("--plan", type=Path, help="read-only strategy diagnostic draft plan")
    parser.add_argument("--strategy-file", type=Path, help="read-only strategy diagnostic draft")
    args = parser.parse_args(argv)
    try:
        import pulse
        if args.action in {"strategy", "hold"}:
            result = strategic_status(pulse, args.code, plan_file=args.plan, strategy_file=args.strategy_file,
                                      hold=args.action == "hold")
        elif args.plan is not None or args.strategy_file is not None:
            result = {"ok": False, "code": args.code, "reason": "drafts are only for strategy diagnostics"}
        else:
            command = start if args.action == "start" else check
            result = command(pulse, args.code, key=args.key, item=args.item, event=args.event)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result = {"ok": False, "code": args.code, "reason": str(exc)}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
