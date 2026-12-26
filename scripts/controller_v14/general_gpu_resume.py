"""Submit once or recover the original GPU queue ID for an active local Bridge attempt."""

import argparse
from contextlib import contextmanager
from hmac import compare_digest
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import general
import plan_strategy
from general_bridge import ATTEMPT, EXECUTION_ROUTE, load_queue, queue_row_belongs_to
from general_local import read_state, validate_binding
from general_store import atomic, encoded, find_repo_root, runtime_root, scoped
from plan_gate import read_object
from plan_strategy import digest


CODE_DIR = Path(__file__).resolve().parent
ROOT = runtime_root(CODE_DIR)
TASK_ID = re.compile(r"T\d{4,}\Z")
PAYLOAD = re.compile(r"[0-9a-f]{64}\Z")
GUARD_SECONDS = 30


def task_key(topic, request, attempt):
    if (not re.fullmatch(re.escape(topic) + r"-general-execution-\d{4,}-[0-9a-f]{10}", request)
            or not ATTEMPT.fullmatch(attempt)):
        raise ValueError("expected the original execution request and attempt")
    return request


def original_file(path):
    if path.resolve() != path:
        raise ValueError("redirected original execution or queue path")
    return path


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def require_id(row):
    if not TASK_ID.fullmatch(str(row.get("id") or "")):
        raise ValueError("invalid original GPU queue ID; reconcile")
    return row["id"]


def read_gpu_store(queue):
    """Read the original queue without its empty fallback for a lost file."""
    data = queue._read_json(original_file(queue.QUEUE_DIR / queue.STORE), None)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("tasks"), list):
        raise ValueError("original GPU store unavailable; reconcile before continuing")
    ids = [int(require_id(row)[1:]) for row in data["tasks"]]
    next_id = data.get("next")
    if (type(next_id) is not int or next_id < 1 or len(set(ids)) != len(ids)
            or any(not 1 <= key < next_id for key in ids)):
        raise ValueError("original GPU store identity is inconsistent; reconcile")
    return data


@contextmanager
def replace_attribute(obj, name, replacement):
    original = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        setattr(obj, name, original)


class RunnerArguments(Exception):
    pass


def runner_arguments(queue, argv):
    """Use the runner's real parser while returning before its preflight or dispatch."""
    from general_bridge import load_queue_file

    runner = load_queue_file(Path(queue.RRE), "general_gpu_runner_arguments")

    class ParseOnly(argparse.ArgumentParser):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, allow_abbrev=False)

        def parse_args(self, *args, **kwargs):
            values = super().parse_args(argv)
            names = [token.split("=", 1)[0] for token in argv if token.startswith("--")]
            repeats = {name for name in names if names.count(name) > 1}
            if repeats - {"--extra-upload", "--require-key"}:
                raise ValueError("duplicate runner options could change the original GPU contract")
            raise RunnerArguments(values)

    with replace_attribute(runner, "argparse", SimpleNamespace(ArgumentParser=ParseOnly)):
        try:
            runner.main()
        except RunnerArguments as parsed:
            return parsed.args[0]
    raise ValueError("original runner did not expose its argument parser")


class Submission:
    def __init__(self, controller, queue, topic, request, attempt, mail):
        self.controller = controller
        self.queue = queue
        self.topic = topic
        self.task = task_key(topic, request, attempt)
        self.request, self.attempt, self.mail = request, attempt, mail
        self.area = controller.path(topic)
        self.identity = dict(topic=topic, request=request, attempt=attempt)

    @contextmanager
    def topic_lock(self):
        # Windows byte locking and POSIX flock are the same primitives as general_store.lock.
        with self.queue._file_lock(original_file(self.area / ".lock")) as got:
            if not got:
                raise ValueError("original topic transaction is busy")
            yield

    def authority(self, *, new):
        controller = self.controller
        state = read_state(self.area)
        record = state["requests"][self.request]
        batch = state["batch"]
        selected = [(item, row) for item, row in batch["items"].items() if row.get("request") == self.request]
        if (not state.get("local_handoff") or record.get("local_handoff") != state["local_handoff"]
                or record.get("id") != self.request or record.get("topic") != self.topic
                or record.get("role") != "execution" or len(selected) != 1):
            raise ValueError("request does not belong to the current local execution")
        item, slot = selected[0]
        contract = record["contract"]
        if (slot.get("status") != "started" or slot.get("attempt") != self.attempt
                or contract.get("execution_route") != EXECUTION_ROUTE or contract.get("allow_gpu") is not True
                or contract.get("allow_write") is not True or contract.get("isolated_workdir") != slot.get("workdir")
                or contract.get("sandbox_mode") != "workspace-write"):
            raise ValueError("request is outside the original started GPU contract")
        request, job, _ = controller.bridge.receipt(record, "running", attempt=self.attempt, check_due=new)
        index = controller.bridge.state(required=True)["by_request_key"][self.request]
        if (index.get("primary_mail") != self.mail or job.get("contract") != contract
                or not job.get("worker_stamp") or not controller.bridge.host._runner_alive(job)):
            raise ValueError("original local Bridge execution worker cannot be verified")
        attempt_dir = original_file(request.parent / "attempts" / self.attempt)
        token = read_object(original_file(attempt_dir / "start-token.json").read_bytes())
        start = read_object(original_file(request.parent / "start.json").read_bytes())
        token_hash = slot.get("token_sha256")
        want = {**self.identity, "item": item, "event": batch["event"], "token_sha256": token_hash}
        if (set(token) != {"request", "attempt", "token"} or token.get("request") != self.request
                or token.get("attempt") != self.attempt or not isinstance(token.get("token"), str)
                or not isinstance(token_hash, str) or not PAYLOAD.fullmatch(token_hash)
                or not compare_digest(digest(token["token"].encode()), token_hash)
                or any(start.get(key) != value for key, value in want.items())
                or os.path.lexists(request.parent / "start-denied.json")):
            raise ValueError("original execution start and token do not match")
        work = original_file(controller.repository / slot["workdir"])
        experiment = scoped(controller.repository, state["pack"]["experiment_dir"])
        if scoped(controller.repository, slot["workdir"]) != work or work.parent != experiment / "gpt-work":
            raise ValueError("invalid isolated work directory")
        budget = general.resources(slot["contract"]["budget"])
        if contract.get("budget_gpuh") != budget["gpu_hours"] or budget["gpu_hours"] <= 0:
            raise ValueError("no matching signed GPU budget")
        if new:
            validate_binding(controller, self.area, state)
            if plan_strategy.stopped(self.area, self.topic):
                raise ValueError("topic stopped before GPU submission")
            controller.active_item(self.area, state, item)
            cap = general.effective_budget(state, area=self.area, repository=controller.repository)
            if general.exceeds(general.add_costs(state["spent"], budget), cap):
                raise ValueError("cumulative topic budget cannot fund this submission")
        session_ids = {state["pack"]["direction"], state["pack"]["owner"], controller.direction_session(state),
                       job.get("thread_id"), job.get("codex_thread_id")}
        return SimpleNamespace(dir=attempt_dir, work=work, experiment=experiment, budget=budget,
                               stage=slot["contract"]["stage"], cids=session_ids)

    def journal(self, auth):
        path = original_file(auth.dir / "gpu-submission.json")
        if not path.exists():
            return path, None
        found = read_object(path.read_bytes())
        if (set(found) != {"schema_version", "topic", "request", "attempt", "task", "payload_sha256", "id", "output", "queue_next"}
                or found["schema_version"] != 1 or found["task"] != self.task
                or type(found["queue_next"]) is not int or found["queue_next"] < 1
                or not PAYLOAD.fullmatch(str(found["payload_sha256"]))
                or (found["id"] is not None and not TASK_ID.fullmatch(str(found["id"])))
                or any(found.get(key) != value for key, value in self.identity.items())):
            raise ValueError("original GPU submission journal conflicts; reconcile")
        output = scoped(self.controller.repository, found["output"])
        if not output.is_relative_to(auth.work) or output.suffix != ".json":
            raise ValueError("original GPU journal output path changed; reconcile")
        return path, found

    def matching(self, auth, data, *, payload=None, output=None, legacy_payload=None):
        path, journal = self.journal(auth)
        accepted_payloads = {p for p in (payload, legacy_payload) if p is not None}
        if journal and accepted_payloads and journal["payload_sha256"] not in accepted_payloads:
            raise ValueError("different GPU payload for the original execution; use status or wait")
        bstate_gr = self.controller.bridge.state()
        by_rk_gr = bstate_gr.get("by_request_key") if isinstance(bstate_gr, dict) else None
        known_rks_gr = set(by_rk_gr) if isinstance(by_rk_gr, dict) else set()
        rows = [
            row for row in data["tasks"]
            if queue_row_belongs_to(row, self.request, known_requests=known_rks_gr)
        ]
        if journal and data["next"] < journal["queue_next"]:
            raise ValueError("original GPU queue went backwards after submission intent; reconcile")
        if len(rows) > 1 or (journal and journal["id"] and (not rows or rows[0]["id"] != journal["id"])):
            raise ValueError("original GPU task is missing or ambiguous; reconcile")
        if rows:
            row = rows[0]
            binding = row.get("codex_general")
            local = self.queue._local_json(row["argv"])
            if (not journal or binding != {**self.identity, "payload_sha256": journal["payload_sha256"]}
                    or row.get("topic") != self.topic or row.get("argv_task") != self.task
                    or row.get("lane") != "gpt" or row.get("stage") != auth.stage
                    or local != scoped(self.controller.repository, journal["output"])
                    or (output is not None and output != local)):
                raise ValueError("existing GPU task belongs to an unverified or conflicting submission; reconcile original ID")
            return path, journal, row
        if journal:
            first = journal["queue_next"]
            if sum(int(row["id"][1:]) >= first for row in data["tasks"]) != data["next"] - first:
                raise ValueError("GPU queue records after the original submission intent are incomplete; reconcile")
            original_output = scoped(self.controller.repository, journal["output"])
            if output is not None and output != original_output:
                raise ValueError("the GPU output differs from the original submission intent")
            output = original_output
        if output is not None:
            if os.path.lexists(output) or os.path.lexists(output.with_name(output.name + ".pending")):
                raise ValueError("existing result or reservation requires original GPU reconciliation")
            for row in data["tasks"]:
                if (row.get("topic") == self.topic and (row.get("status") not in self.queue.TERMINAL
                                                        or row.get("reconcile_needed") is True)):
                    raise ValueError("active or unreconciled GPU work already exists for this topic")
                if self.queue._local_json(row.get("argv") or []) == output:
                    raise ValueError("the output is already associated with an original GPU task")
        residue = next(auth.work.rglob("*.pending"), None)
        if residue is not None:
            raise ValueError(f"unresolved remote reservation in original work directory: {residue.name}")
        return path, journal, None

    def snapshot(self, *, payload=None, output=None, record_id=False, legacy_payload=None):
        with self.topic_lock():
            auth = self.authority(new=False)
            with self.queue._file_lock(original_file(self.queue.QUEUE_DIR / self.queue.LOCK)) as got:
                if not got:
                    raise ValueError("original GPU queue lock is busy")
                path, journal, row = self.matching(
                    auth, read_gpu_store(self.queue), payload=payload, output=output, legacy_payload=legacy_payload
                )
                if record_id and row and journal["id"] is None:
                    atomic(path, encoded({**journal, "id": require_id(row)}))
                return row

    def _payload_details(self, auth, args):
        argv = list(args.rre_args)
        if argv[:1] != ["--"]:
            raise ValueError("separate original queue and runner parameters with --")
        argv.pop(0)
        runner = runner_arguments(self.queue, argv)
        if (args.topic != self.topic or args.lane != "gpt" or args.no_check or args.override
                or args.stage != auth.stage or self.queue._opt(argv, "--stage") not in {None, auth.stage}
                or runner.task != self.task or runner.resume_attempt or runner.allow_unregistered
                or runner.dry_run or runner.l40s_resource == "cpu"
                or self.queue._opt(argv, "--node") is not None
                or (args.cid and args.cid not in auth.cids)):
            raise ValueError("GPU submission must use the original task, gpt lane, stage and strict preflight")
        wall = runner.remote_timeout + GUARD_SECONDS
        if (runner.remote_timeout <= 0 or not finite_number(args.est_gpuh)
                or not wall / 3600 <= args.est_gpuh <= auth.budget["gpu_hours"]
                or not 0 < runner.remote_cpu_limit <= auth.budget["cpu_seconds"]
                or args.vram_mib <= 0 or runner.vram_mib <= 0):
            raise ValueError("remote time and CPU limits or GPU estimate exceed the signed resource envelope")
        repo = self.controller.repository.resolve()
        exp_dir = (repo / runner.dir).resolve()
        candidate = (repo / runner.script).resolve()
        script = candidate if candidate.is_file() else (exp_dir / runner.script).resolve()
        # Validate canonical shared helpers without following file or parent-directory symlinks.
        shared_common: set[Path] = set()
        auto_common: list[Path] = []
        for name in ("tier1_harness.py", "stage0_3d_runners.py"):
            raw_common = repo / "experiments" / "common" / name
            if os.path.lexists(raw_common):
                resolved_common = raw_common.resolve()
                if resolved_common != raw_common or not resolved_common.is_file():
                    raise ValueError(f"redirected or invalid shared common helper path: {raw_common}")
                shared_common.add(raw_common)
                auto_common.append(raw_common)
        extra_paths = [repo / upload for upload in runner.extra_upload]
        extra_resolved = [p.resolve() for p in extra_paths]
        explicit_inputs = [script, *extra_resolved]
        output = self.queue._local_json(argv)
        if (not exp_dir.is_dir() or not (exp_dir == auth.experiment or exp_dir.is_relative_to(auth.work))
                or not script.is_relative_to(exp_dir)
                or not script.is_relative_to(auth.work)
                or not script.is_file()
                or any(
                    not p.is_file()
                    or p != raw_p
                    or not (p.is_relative_to(auth.experiment) or raw_p in shared_common)
                    for raw_p, p in zip(extra_paths, extra_resolved)
                )
                or output is None or not output.is_relative_to(auth.work) or output.suffix != ".json"):
            raise ValueError("GPU runner script and output must stay in the original work directory and uploads within the signed experiment")
        # Include runner-auto-attached shared helpers in effective input hash so changes between preflight and commit
        # are always caught, while preserving legacy_payload for idempotent matching of already-inflight journals.
        effective_inputs = list(explicit_inputs)
        for cmn in auto_common:
            if cmn not in effective_inputs:
                effective_inputs.append(cmn)
        base_raw = {k: v for k, v in vars(args).items() if k != "fn"}
        raw_new = {**base_raw, "input_sha256": [self.queue._file_sha256(path) for path in effective_inputs]}
        raw_legacy = {**base_raw, "input_sha256": [self.queue._file_sha256(path) for path in explicit_inputs]}
        if not all(raw_new["input_sha256"]):
            raise ValueError("a staged GPU input disappeared or became unreadable")
        return digest(encoded(raw_new)), output, digest(encoded(raw_legacy))

    def payload(self, auth, args):
        new_payload, output, _ = self._payload_details(auth, args)
        return new_payload, output

    def submit(self, args):
        auth = self.authority(new=False)
        payload, output, legacy_payload = self._payload_details(auth, args)
        row = self.snapshot(payload=payload, output=output, record_id=True, legacy_payload=legacy_payload)
        if row:
            return row
        # Validate before possibly lengthy preflight, then again just before the authoritative commit.
        self.authority(new=True)
        original_mutate = self.queue.mutate

        def commit(add):
            with self.topic_lock():
                current = self.authority(new=True)
                if self.payload(current, args) != (payload, output):
                    raise ValueError("GPU submission payload changed during strict preflight")

                def locked_add(data):
                    authoritative = read_gpu_store(self.queue)
                    if authoritative != data:
                        raise ValueError("original GPU queue changed outside its transaction lock")
                    path, journal, existing = self.matching(
                        current, data, payload=payload, output=output, legacy_payload=legacy_payload
                    )
                    if existing:
                        return "ALREADY_QUEUED", existing
                    queue_next = data["next"]
                    tag, task = add(data)
                    if tag == "QUEUED":
                        task["codex_general"] = {**self.identity, "payload_sha256": payload}
                        if journal is None:
                            atomic(path, encoded({"schema_version": 1, **task["codex_general"],
                                                  "task": self.task, "id": None, "queue_next": queue_next,
                                                  "output": output.relative_to(self.controller.repository).as_posix()}))
                    return tag, task

                # The dispatcher claims work under the same lock, so flush the original write before releasing it.
                original_write = self.queue._atomic_write

                def durable_write(path, data):
                    original_write(path, data)
                    with path.open("r+b") as stream:
                        os.fsync(stream.fileno())

                with replace_attribute(self.queue, "_atomic_write", durable_write):
                    tag, task = original_mutate(locked_add)
                if tag in {"QUEUED", "ALREADY_QUEUED"}:
                    path, journal = self.journal(current)
                    atomic(path, encoded({**journal, "id": require_id(task)}))
                return tag, task

        native = self.queue.cmd_submit
        with replace_attribute(self.queue, "mutate", commit):
            rc = native(args)
        if rc != 0:
            raise ValueError(f"original GPU queue rejected submission with code {rc}")
        row = self.snapshot(payload=payload, output=output)
        if row is None:
            raise ValueError("original queue write cannot be confirmed; reconcile")
        return row


def can_retry_intent(queue_dir, intent_path):
    """Read-only crash proof for the original Bridge recovery while it holds its topic lock."""
    try:
        repo = find_repo_root(ROOT)
        path = original_file(Path(intent_path))
        found = read_object(path.read_bytes())
        topic, request, attempt = (found[key] for key in ("topic", "request", "attempt"))
        controller = general.Controller(ROOT, repository=repo, local=True)
        queue = load_queue(Path(queue_dir).resolve(), repo)
        submission = Submission(controller, queue, topic, request, attempt, None)
        state = read_state(submission.area)
        record = state["requests"][request]
        original = original_file(repo / record["request"])
        if (record["local_handoff"] != state["local_handoff"] or digest(original.read_bytes()) != record["request_sha256"]
                or path != original.parent / "attempts" / attempt / "gpu-submission.json"):
            return False
        work = scoped(repo, record["contract"]["isolated_workdir"])
        auth = SimpleNamespace(dir=path.parent, work=work, stage=record["contract"]["stage"])
        with queue._file_lock(original_file(queue.QUEUE_DIR / queue.LOCK)) as got:
            if not got:
                return False
            _, journal, row = submission.matching(auth, read_gpu_store(queue))
            return journal == found and journal["id"] is None and row is None
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError, SystemExit):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("submit-once", add_help=False)
    actions.add_parser("status")
    wait = actions.add_parser("wait")
    wait.add_argument("--timeout", type=int, default=14400)
    args, native_args = parser.parse_known_args(argv)
    if args.action != "submit-once" and native_args:
        parser.error("unexpected arguments")
    try:
        if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
            raise ValueError("the active local Bridge execution environment is required")
        identity = [os.environ[f"CODEX_GENERAL_GPU_{key}"] for key in ("TOPIC", "REQUEST", "ATTEMPT", "MAIL")]
        controller = general.Controller(ROOT, local=True)
        queue = load_queue(controller.bridge.state_path.parent, controller.repository)
        submission = Submission(controller, queue, *identity)
        if args.action == "submit-once":
            native = queue.cmd_submit

            def run_once(options):
                with replace_attribute(queue, "cmd_submit", native):
                    row = submission.submit(options)
                print(encoded({"id": row["id"], "status": row["status"], "reconcile_needed": row.get("reconcile_needed")}).decode(), end="")
                return 0

            with replace_attribute(queue, "cmd_submit", run_once):
                return queue.main(["submit", *native_args])
        row = submission.snapshot()
        if row is None:
            print(encoded({"id": None, "status": "not_submitted"}).decode(), end="")
            return 0 if args.action == "status" else 1
        print(encoded({"id": row["id"], "status": row["status"], "reconcile_needed": row.get("reconcile_needed")}).decode(), end="", flush=True)
        if args.action == "status":
            return 0
        if row.get("reconcile_needed") is True:
            raise ValueError("original GPU task requires reconciliation; retain its reservation")
        if args.timeout <= 0:
            raise ValueError("wait timeout must be positive")
        return queue.main(["wait", "--id", row["id"], "--timeout", str(args.timeout)])
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(encoded({"status": "pending_reconciliation", "reason": str(exc)}).decode(), end="", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
