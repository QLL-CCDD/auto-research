"""Single-process PyTorch checkpoints for one authorized training attempt."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Protocol
import hmac
import json
import math
import os
import platform
import random
import re
import secrets
import signal
import stat
import subprocess
import tempfile
import time

import numpy as np
import torch


_SCHEMA = 1
_DIGEST = re.compile(r"[0-9a-f]{64}")


class CheckpointError(RuntimeError):
    """The original checkpoint or execution scope needs attention."""


@dataclass(frozen=True)
class RunIdentity:
    topic: str
    request_key: str
    attempt_id: str
    protocol_sha256: str
    inputs_sha256: str

    def __post_init__(self):
        for field in (self.topic, self.request_key, self.attempt_id):
            if not isinstance(field, str) or not field.strip():
                raise ValueError("Topic, request key and attempt ID must be nonempty")
        for digest in (self.protocol_sha256, self.inputs_sha256):
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise ValueError("Use the original lowercase protocol and input SHA-256 digests")


@dataclass(frozen=True)
class CheckpointSchedule:
    total_steps: int
    every_steps: int
    deadline_unix: float
    replay_uncommitted: bool = False

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.total_steps, self.every_steps)):
            raise ValueError("total_steps and every_steps must be positive integers")
        if (type(self.deadline_unix) not in (int, float) or
                not math.isfinite(self.deadline_unix) or self.deadline_unix <= 0):
            raise ValueError("Use the original absolute Unix deadline")
        if type(self.replay_uncommitted) is not bool:
            raise ValueError("replay_uncommitted must be a boolean")


class ReplayState(Protocol):
    def state_dict(self) -> Any: ...

    def load_state_dict(self, state: Any) -> None: ...


@dataclass
class Training:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    step: Callable[[int], None]
    finish: Callable[[], Any]
    data: ReplayState | None
    sampler: ReplayState | None
    environment: ReplayState | None
    scheduler: ReplayState | None = None
    scaler: ReplayState | None = None


@dataclass(frozen=True)
class TrainingOutcome:
    step: int
    result: Any
    cached: bool
    replay_count: int


@dataclass(frozen=True)
class _Head:
    phase: str = "initialize"
    step: int = 0
    previous: int | None = None
    replay_count: int = 0
    result: Any = None


def _json(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _checksum(handle):
    digest = sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _sync_directory(path):
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _require_kind(path, check):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise CheckpointError(f"Missing checkpoint path {path}") from exc
    if not check(mode):
        raise CheckpointError(f"Unexpected checkpoint path type {path}")
    return mode


@contextmanager
def _locked(path):
    _require_kind(path, stat.S_ISREG)
    with path.open("r+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CheckpointError(f"Cannot take exclusive checkpoint lock {path}") from exc
        yield


def _sync_new_file(path, content):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _save_atomically(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-",
                                     delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


class _Store:
    def __init__(self, directory, identity, schedule):
        self.directory = Path(directory)
        self.schedule = schedule
        self.binding = {"schema": _SCHEMA, "identity": asdict(identity),
                        "schedule": asdict(schedule)}
        self.key = None

    def _first_launch(self, resume_only):
        marker = self.directory.with_name(f".{self.directory.name}.training-attempt.json")
        if not os.path.lexists(marker):
            if resume_only or os.path.lexists(self.directory):
                raise CheckpointError(f"Missing original training launch marker {marker}")
            _check_deadline(self.schedule)
            try:
                _sync_new_file(marker, _json(self.binding))
            except FileExistsError:
                # A concurrent process created the marker. Only that process may initialize.
                pass
            else:
                _sync_directory(marker.parent)
                return True
        _require_kind(marker, stat.S_ISREG)
        if marker.read_bytes() != _json(self.binding):
            raise CheckpointError(f"Training launch marker conflicts with the original attempt: {marker}")
        return False

    @contextmanager
    def open(self, resume_only):
        lock_path = self.directory / "lock"
        key_path = self.directory / "key"
        start = self._first_launch(resume_only)
        if start:
            try:
                self.directory.mkdir(mode=0o700)
            except FileExistsError as exc:
                raise CheckpointError("Start requires a new checkpoint directory") from exc
            _sync_directory(self.directory.parent)
            _sync_new_file(lock_path, b"\0")
        mode = _require_kind(self.directory, stat.S_ISDIR)
        if os.name != "nt" and mode & 0o077:
            raise CheckpointError("Checkpoint directory must be private to the attempt owner")
        with _locked(lock_path):
            if start:
                _sync_new_file(key_path, secrets.token_bytes(32))
            key_mode = _require_kind(key_path, stat.S_ISREG)
            if os.name != "nt" and key_mode & 0o077:
                raise CheckpointError("Checkpoint key permissions are too broad")
            self.key = key_path.read_bytes()
            if len(self.key) != 32:
                raise CheckpointError("Invalid checkpoint key")
            if start:
                self.write_head(_Head())
            yield

    def _seal(self, kind, record):
        body = {"binding": self.binding, "kind": kind, "record": record}
        return _json({"body": body, "mac": hmac.digest(self.key, _json(body), "sha256").hex()})

    def _unseal(self, path, kind):
        _require_kind(path, stat.S_ISREG)
        try:
            signed = json.loads(path.read_bytes())
            body, mac = signed["body"], signed["mac"]
            verified = hmac.compare_digest(hmac.digest(self.key, _json(body), "sha256").hex(), mac)
            if not verified:
                raise CheckpointError(f"Checkpoint authentication failed at {path}")
            if _json(body["binding"]) != _json(self.binding) or body["kind"] != kind:
                raise CheckpointError(f"Checkpoint identity or schedule conflict at {path}")
            return body["record"]
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"Invalid checkpoint metadata at {path}") from exc

    def write_head(self, head):
        _save_atomically(self.directory / "head.json", self._seal("head", asdict(head)))

    def read_head(self):
        try:
            head = _Head(**self._unseal(self.directory / "head.json", "head"))
        except TypeError as exc:
            raise CheckpointError("Invalid checkpoint head") from exc
        if (head.phase not in ("initialize", "ready", "training", "finalizing", "complete") or
                type(head.step) is not int or not 0 <= head.step <= self.schedule.total_steps or
                type(head.replay_count) is not int or head.replay_count < 0 or
                (head.previous is not None and
                 (type(head.previous) is not int or not 0 <= head.previous < head.step)) or
                (head.phase == "initialize" and head.step != 0) or
                (head.phase == "training" and head.step == self.schedule.total_steps) or
                (head.phase in ("finalizing", "complete") and head.step != self.schedule.total_steps)):
            raise CheckpointError("Checkpoint head points to an invalid training phase or step")
        return head

    def _generation(self, step):
        return self.directory / f"step-{step:012d}"

    def _staging(self, step):
        return self.directory / f".step-{step:012d}.staging"

    @contextmanager
    def checked_archive(self, directory, step):
        _require_kind(directory, stat.S_ISDIR)
        seal = self._unseal(directory / "seal.json", "state")
        archive = directory / "state.pt"
        _require_kind(archive, stat.S_ISREG)
        with archive.open("rb") as handle:
            if seal != {"step": step, "sha256": _checksum(handle)}:
                raise CheckpointError(f"Checkpoint step or content checksum failed at {archive}")
            handle.seek(0)
            yield handle

    def _publish(self, step):
        target = self._generation(step)
        if os.path.lexists(target):
            raise CheckpointError(f"Checkpoint already exists at {target}")
        self._staging(step).rename(target)
        _sync_directory(self.directory)

    def capture(self, training, step):
        target = self._generation(step)
        staging = self._staging(step)
        if os.path.lexists(target) or os.path.lexists(staging):
            raise CheckpointError(f"Cannot overwrite checkpoint generation {target}")
        state = _training_state(training, step)
        _validate_state(state)
        staging.mkdir(mode=0o700)
        archive = staging / "state.pt"
        with archive.open("x+b") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.seek(0)
            digest = _checksum(handle)
        _sync_new_file(staging / "seal.tmp", self._seal("state", {"step": step, "sha256": digest}))
        (staging / "seal.tmp").rename(staging / "seal.json")
        _sync_directory(staging)
        self._publish(step)

    def recover_commit(self, step):
        target = self._generation(step)
        staging = self._staging(step)
        if os.path.lexists(target):
            if os.path.lexists(staging):
                raise CheckpointError(f"Conflicting checkpoint generations for step {step}")
            with self.checked_archive(target, step):
                return True
        if os.path.lexists(staging):
            _require_kind(staging, stat.S_ISDIR)
            if os.path.lexists(staging / "seal.json"):
                with self.checked_archive(staging, step):
                    _sync_directory(staging)
                self._publish(step)
                return True
        return False

    def _remove_generation(self, directory, allowed):
        if not os.path.lexists(directory):
            return
        _require_kind(directory, stat.S_ISDIR)
        files = tuple(directory.iterdir())
        for path in files:
            if path.name not in allowed:
                raise CheckpointError(f"Unexpected checkpoint file {path}")
            _require_kind(path, stat.S_ISREG)
        for path in files:
            path.unlink()
        directory.rmdir()
        _sync_directory(self.directory)

    def discard_staging(self, step):
        self._remove_generation(self._staging(step), {"seal.tmp", "state.pt"})

    def clear_previous(self, head):
        if head.previous is not None:
            self._remove_generation(self._generation(head.previous), {"seal.json", "state.pt"})

    def load(self, step):
        with self.checked_archive(self._generation(step), step) as handle:
            try:
                state = torch.load(handle, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise CheckpointError(f"Could not deserialize trusted checkpoint at step {step}") from exc
        if state["step"] != step:
            raise CheckpointError("Checkpoint payload points to a different optimizer step")
        return state


def _check_deadline(schedule):
    if time.time() >= schedule.deadline_unix:
        raise CheckpointError("The original training deadline has passed")


def _runtime(training):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise CheckpointError("Distributed training needs a checkpoint for every rank")
    tensors = dict(training.model.named_parameters()) | dict(training.model.named_buffers())
    if any(tensor.device.type not in ("cpu", "cuda") for tensor in tensors.values()):
        raise CheckpointError("Checkpoint training supports the CPU and one visible CUDA device")
    devices = []
    if torch.cuda.is_initialized():
        if torch.cuda.device_count() != 1:
            raise CheckpointError("Expose only the CUDA device assigned to this attempt")
        device = torch.cuda.get_device_properties(0)
        devices.append((device.name, device.major, device.minor, device.total_memory))
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "devices": devices,
        "cudnn": torch.backends.cudnn.version(), "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "num_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "tensors": [(name, tuple(tensor.shape), str(tensor.dtype), str(tensor.device))
                    for name, tensor in tensors.items()],
        "types": {
            name: (type(component).__module__, type(component).__qualname__)
            for name, component in {"model": training.model, "optimizer": training.optimizer,
                                    **_replay_components(training)}.items() if component is not None
        },
    }


def _validate_state(value):
    allowed_atoms = (type(None), bool, int, float, str, bytes, torch.Tensor,
                     torch.nn.Parameter, torch.dtype, torch.device)
    if type(value) in allowed_atoms:
        return
    if type(value) in (dict, OrderedDict, Counter):
        for key, entry in value.items():
            _validate_state(key)
            _validate_state(entry)
        for entry in vars(value).values() if hasattr(value, "__dict__") else ():
            _validate_state(entry)
        return
    if type(value) in (tuple, list):
        for entry in value:
            _validate_state(entry)
        return
    raise CheckpointError(f"Unsupported checkpoint state type {type(value).__name__}")


def _replay_components(training):
    return {name: getattr(training, name) for name in
            ("scheduler", "scaler", "data", "sampler", "environment")}


def _training_state(training, step):
    runtime = _runtime(training)
    if runtime["devices"]:
        torch.cuda.synchronize(0)
    components = {}
    for name, component in _replay_components(training).items():
        if component is not None:
            components[name] = component.state_dict()
    state = {
        "step": step, "runtime": runtime, "model": training.model.state_dict(),
        "model_modes": {name: module.training for name, module in training.model.named_modules()},
        "optimizer": training.optimizer.state_dict(), "components": components,
    }
    rng_name, rng_keys, rng_cursor, rng_has_gauss, rng_cached = np.random.get_state()
    return {**state,
        "python_rng": random.getstate(),
        "numpy_rng": (rng_name, rng_keys.tolist(), rng_cursor, rng_has_gauss, rng_cached),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def _restore_training_state(training, state):
    if _runtime(training) != state["runtime"]:
        raise CheckpointError("Training runtime or device configuration changed")
    active = {name: component for name, component in _replay_components(training).items()
              if component is not None}
    modules = dict(training.model.named_modules())
    if active.keys() != state["components"].keys() or modules.keys() != state["model_modes"].keys():
        raise CheckpointError("Training component configuration changed")
    training.model.load_state_dict(state["model"], strict=True)
    for name, module in modules.items():
        module.training = state["model_modes"][name]
    training.optimizer.load_state_dict(state["optimizer"])
    for name, component in active.items():
        component.load_state_dict(state["components"][name])
    random.setstate(state["python_rng"])
    name, keys, cursor, cached_flag, cached = state["numpy_rng"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), cursor, cached_flag, cached))
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _next_step(head, schedule):
    return min(head.step + schedule.every_steps, schedule.total_steps)


def _advance(store, head, step):
    advanced = replace(head, phase="ready", step=step,
                       previous=head.step if head.phase == "training" else None)
    store.write_head(advanced)
    store.clear_previous(advanced)
    return advanced


def _resume(store, head):
    store.clear_previous(head)
    if head.phase == "initialize":
        if store.recover_commit(0):
            return _advance(store, head, 0)
        store.discard_staging(0)
    if head.phase == "training":
        target = _next_step(head, store.schedule)
        if store.recover_commit(target):
            return _advance(store, head, target)
    if head.phase in ("training", "finalizing"):
        _check_deadline(store.schedule)
        if not store.schedule.replay_uncommitted:
            raise CheckpointError(f"Interrupted {head.phase} has no durable commit; replay is disabled")
        if head.phase == "training":
            store.discard_staging(target)
        head = replace(head, replay_count=head.replay_count + 1)
        store.write_head(head)
    return head


def run_training(checkpoint_dir, identity: RunIdentity, schedule: CheckpointSchedule,
                 build: Callable[[], Training], *, resume_only: bool = False) -> TrainingOutcome:
    """Automatically start, resume, or reuse one attempt in its original private directory."""
    store = _Store(checkpoint_dir, identity, schedule)
    with store.open(resume_only):
        head = _resume(store, store.read_head())
        if head.phase == "complete":
            with store.checked_archive(store._generation(head.step), head.step):
                pass
            return TrainingOutcome(head.step, head.result, True, head.replay_count)
        _check_deadline(schedule)
        saved = None if head.phase == "initialize" else store.load(head.step)
        training = build()
        if saved is None:
            store.capture(training, 0)
            head = _advance(store, head, 0)
        else:
            try:
                _restore_training_state(training, saved)
            except Exception as exc:
                raise CheckpointError(f"Cannot restore checkpoint at step {head.step}: {exc}") from exc
            del saved
        while head.step < schedule.total_steps:
            _check_deadline(schedule)
            target = _next_step(head, schedule)
            head = replace(head, phase="training")
            store.write_head(head)
            for step in range(head.step + 1, target + 1):
                _check_deadline(schedule)
                training.step(step)
            store.capture(training, target)
            head = _advance(store, head, target)
        _check_deadline(schedule)
        store.write_head(replace(head, phase="finalizing"))
        _check_deadline(schedule)
        result = json.loads(_json(training.finish()))
        finished = replace(head, phase="complete", result=result)
        store.write_head(finished)
        return TrainingOutcome(finished.step, finished.result, False, finished.replay_count)


def _unexpected_exit(returncode):
    if os.name == "nt":
        return returncode & 0xffffffff in (0xc0000005, 0xc000001d, 0xc0000409)
    faults = (signal.SIGKILL, signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT, signal.SIGILL)
    return -returncode in faults


def _stop_child(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def _run_child(argv, schedule, cancelled, resume_only):
    if cancelled is not None and cancelled():
        return 130
    remaining = schedule.deadline_unix - time.time()
    if remaining <= 0:
        return 124
    environment = None
    if resume_only:
        environment = dict(os.environ, AUTORESEARCH_TRAINING_RESUME_ONLY="1")
    process = subprocess.Popen(argv, env=environment)
    try:
        return process.wait(timeout=max(0, schedule.deadline_unix - time.time()))
    except subprocess.TimeoutExpired:
        _stop_child(process)
        return 124
    except BaseException:
        _stop_child(process)
        raise


def _claim_restart(store, exit_status, remaining_budget, cancelled):
    with store.open(resume_only=True):
        receipt = store.directory / "supervised-restart.json"
        if os.path.lexists(receipt):
            store._unseal(receipt, "supervised-restart")
            return False
        head = store.read_head()
        if head.phase == "initialize":
            if not store.recover_commit(0):
                raise CheckpointError("Training process exited before a valid step 0 checkpoint")
        elif head.phase != "training" or not store.recover_commit(_next_step(head, store.schedule)):
            with store.checked_archive(store._generation(head.step), head.step):
                pass
        if cancelled is not None and cancelled():
            return False
        if time.time() >= store.schedule.deadline_unix or not remaining_budget():
            return False
        _sync_new_file(receipt, store._seal("supervised-restart", {"exit_status": exit_status}))
        _sync_directory(store.directory)
        return True


def supervise_training(argv, checkpoint_dir, identity: RunIdentity, schedule: CheckpointSchedule,
                       *, remaining_budget: Callable[[], bool],
                       cancelled: Callable[[], bool] | None = None) -> int:
    """Run a direct child in the original queue group, with at most one crash recovery."""
    if isinstance(argv, (str, bytes)) or not argv:
        raise ValueError("Pass the exact single-process training command as an argument list")
    status = _run_child(argv, schedule, cancelled, resume_only=False)
    if (not schedule.replay_uncommitted or not _unexpected_exit(status) or
            time.time() >= schedule.deadline_unix or (cancelled is not None and cancelled())):
        return status
    store = _Store(checkpoint_dir, identity, schedule)
    if not _claim_restart(store, status, remaining_budget, cancelled):
        return status
    return _run_child(argv, schedule, cancelled, resume_only=True)
