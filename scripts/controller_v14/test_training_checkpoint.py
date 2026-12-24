from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    _HAS_TORCH = True
    _TORCH_ERR = ""
except ImportError as _exc:
    np = None
    torch = None
    _HAS_TORCH = False
    _TORCH_ERR = str(_exc)

if _HAS_TORCH:
    from training_checkpoint import (CheckpointError, CheckpointSchedule, RunIdentity, Training,
                                     _Store, run_training, supervise_training)
    IDENTITY = RunIdentity("NV99-01", "request-1", "attempt-1", "1" * 64, "2" * 64)
else:
    CheckpointError = CheckpointSchedule = RunIdentity = Training = _Store = run_training = supervise_training = None
    IDENTITY = None


class Sampler:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(10)
        self.indices = torch.randperm(4, generator=self.generator)
        self.cursor = 0

    def next(self):
        if self.cursor == len(self.indices):
            self.indices = torch.randperm(4, generator=self.generator)
            self.cursor = 0
        index = self.indices[self.cursor].item()
        self.cursor += 1
        return index

    def state_dict(self):
        return {"generator": self.generator.get_state(), "indices": self.indices,
                "cursor": self.cursor}

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"])
        self.indices = state["indices"]
        self.cursor = state["cursor"]


class Dataset:
    def __init__(self):
        self.random = np.random.default_rng(20)
        self.cursor = 0

    def sample(self, index):
        self.cursor += 1
        return index + self.random.normal() + self.cursor / 10

    def state_dict(self):
        return {"random": self.random.bit_generator.state, "cursor": self.cursor}

    def load_state_dict(self, state):
        self.random.bit_generator.state = state["random"]
        self.cursor = state["cursor"]


class Environment:
    def __init__(self):
        self.random = random.Random(30)
        self.position = 0

    def transition(self):
        self.position += self.random.randrange(4)
        return self.position / 100

    def state_dict(self):
        return {"random": self.random.getstate(), "position": self.position}

    def load_state_dict(self, state):
        self.random.setstate(state["random"])
        self.position = state["position"]


class SimulatedCrash(BaseException):
    pass


class Example:
    def __init__(self, crash_step=None, crash_finish=False, hard_exit=False):
        self.crash_step = crash_step
        self.crash_finish = crash_finish
        self.hard_exit = hard_exit
        self.calls = []
        self.final = None

    def build(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(40)
        random.seed(50)
        np.random.seed(60)
        model = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Dropout(0.3),
                                    torch.nn.Linear(4, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[2, 5], gamma=0.4)
        scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=2)
        sampler, data, environment = Sampler(), Dataset(), Environment()

        def step(number):
            self.calls.append(number)
            sample = data.sample(sampler.next())
            target = environment.transition() + random.random() + np.random.normal()
            optimizer.zero_grad(set_to_none=True)
            loss = (model(torch.tensor([[sample]])) - target).square().mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if number == 2:
                model[1].eval()
            if self.crash_step == number:
                if self.hard_exit:
                    os._exit(27)
                raise SimulatedCrash("interrupted optimizer step")

        def finish():
            if self.crash_finish:
                raise SimulatedCrash("interrupted finalization")
            self.final = deepcopy({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "sampler": sampler.state_dict(), "data": data.state_dict(),
                "environment": environment.state_dict(), "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                "modes": [layer.training for layer in model.modules()],
            })
            return {"prediction": model(torch.tensor([[0.125]])).item(),
                    "next_random": [random.random(), float(np.random.normal()), torch.rand(()).item()]}

        return Training(model, optimizer, step, finish, data, sampler, environment, scheduler, scaler)


def _worker_command(*extra):
    if __name__ == "__main__":
        return [sys.executable, "-B", __file__, *extra]
    parent_dir = str(Path(__file__).resolve().parent)
    code = (
        f"import sys; sys.path.insert(0, {parent_dir!r}); "
        f"import {__name__} as _m; _m._cli(sys.argv[1:])"
    )
    return [sys.executable, "-B", "-c", code, *extra]


def forbidden():
    raise AssertionError("This invocation already had a result or should have stopped")


@unittest.skipUnless(_HAS_TORCH, f"optional torch/numpy dependency unavailable: {_TORCH_ERR}")
class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.TemporaryDirectory()
        self.addCleanup(self.base.cleanup)
        self.directory = Path(self.base.name) / "checkpoint"
        self.schedule = CheckpointSchedule(8, 3, time.time() + 240, True)

    def run_example(self, example, **kwargs):
        return run_training(self.directory, IDENTITY, self.schedule, example.build, **kwargs)

    def assert_state_equal(self, left, right):
        self.assertEqual(type(left), type(right))
        if isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_state_equal(left[key], right[key])
        elif isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for lhs, rhs in zip(left, right):
                self.assert_state_equal(lhs, rhs)
        else:
            self.assertEqual(left, right)

    def test_process_exit_recovers_every_training_state(self):
        baseline = Example()
        expected = run_training(Path(self.base.name) / "baseline", IDENTITY, self.schedule, baseline.build)
        process = subprocess.run(_worker_command("--crash", str(self.directory),
                                 repr(self.schedule.deadline_unix)), capture_output=True, timeout=45)
        self.assertEqual(process.returncode, 27, process.stderr.decode(errors="replace"))
        resumed = Example()
        actual = self.run_example(resumed, resume_only=True)
        self.assertEqual(resumed.calls, [4, 5, 6, 7, 8])
        self.assertEqual(actual.step, 8)
        self.assertEqual(actual.replay_count, 1)
        self.assertEqual(actual.result, expected.result)
        self.assert_state_equal(baseline.final, resumed.final)
        cached = run_training(self.directory, IDENTITY, self.schedule, forbidden)
        self.assertTrue(cached.cached)
        self.assertEqual(cached.result, actual.result)

    def test_committed_state_rolls_forward_without_replay(self):
        original = _Store.write_head

        def crash_after_save(store, head):
            if head.phase == "ready" and head.step == 3:
                raise SimulatedCrash("archive committed, head not updated")
            return original(store, head)

        first = Example()
        with patch.object(_Store, "write_head", crash_after_save), self.assertRaises(SimulatedCrash):
            self.run_example(first)
        self.assertEqual(first.calls, [1, 2, 3])
        resumed = Example()
        outcome = self.run_example(resumed)
        self.assertEqual(resumed.calls, [4, 5, 6, 7, 8])
        self.assertEqual(outcome.replay_count, 0)
        self.assertEqual([path.name for path in self.directory.glob("step-*")], ["step-000000000008"])

    def test_sealed_staging_rolls_forward(self):
        original = _Store._publish

        def crash_before_publish(store, step):
            if step == 3:
                raise SimulatedCrash("durable staging tree")
            return original(store, step)

        with patch.object(_Store, "_publish", crash_before_publish), self.assertRaises(SimulatedCrash):
            self.run_example(Example())
        resumed = Example()
        self.assertEqual(self.run_example(resumed).replay_count, 0)
        self.assertEqual(resumed.calls, [4, 5, 6, 7, 8])

    def test_interrupted_finish_never_repeats_training(self):
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_finish=True))
        resumed = Example()
        outcome = self.run_example(resumed)
        self.assertEqual(resumed.calls, [])
        self.assertEqual(outcome.replay_count, 1)
        self.assertTrue(run_training(self.directory, IDENTITY, self.schedule, forbidden).cached)

    def test_corrupt_archive_fails_before_build(self):
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_step=5))
        archive = self.directory / "step-000000000003" / "state.pt"
        archive.write_bytes(b"truncated")
        with self.assertRaisesRegex(CheckpointError, "checksum"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)
        self.assertEqual(archive.read_bytes(), b"truncated")

    def test_original_identity_and_scope_cannot_be_rebound(self):
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_step=5))
        for field, value in (("topic", "NV99-02"), ("request_key", "another"),
                             ("attempt_id", "second"), ("protocol_sha256", "3" * 64),
                             ("inputs_sha256", "4" * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(CheckpointError, "conflicts"):
                run_training(self.directory, replace(IDENTITY, **{field: value}), self.schedule, forbidden)
        with self.assertRaisesRegex(CheckpointError, "conflicts"):
            run_training(self.directory, IDENTITY,
                         replace(self.schedule, deadline_unix=self.schedule.deadline_unix + 3600), forbidden)
        self.assertEqual(self.run_example(Example()).step, 8)

    def test_missing_marker_or_key_is_never_recreated(self):
        with self.assertRaisesRegex(CheckpointError, "launch marker"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden, resume_only=True)
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_step=5))
        marker = self.directory.with_name(".checkpoint.training-attempt.json")
        marker.rename(marker.with_suffix(".saved"))
        with self.assertRaisesRegex(CheckpointError, "launch marker"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)
        marker.with_suffix(".saved").rename(marker)
        key = self.directory / "key"
        key.unlink()
        with self.assertRaisesRegex(CheckpointError, "key"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)
        self.assertFalse(key.exists())
        moved = self.directory.with_name("moved")
        self.directory.rename(moved)
        with self.assertRaisesRegex(CheckpointError, "Missing checkpoint path"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)
        self.assertFalse(self.directory.exists())

    def test_tampered_head_does_not_load(self):
        self.run_example(Example())
        head = self.directory / "head.json"
        head.write_bytes(head.read_bytes().replace(b'"step":8', b'"step":1'))
        with self.assertRaisesRegex(CheckpointError, "authentication failed"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)

    def test_unchanged_deadline_and_nonreplayable_interruption(self):
        self.schedule = replace(self.schedule, replay_uncommitted=False)
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_step=5))
        with self.assertRaisesRegex(CheckpointError, "replay is disabled"):
            run_training(self.directory, IDENTITY, self.schedule, forbidden)
        with patch("training_checkpoint.time.time", return_value=self.schedule.deadline_unix + 1):
            with self.assertRaisesRegex(CheckpointError, "deadline has passed"):
                run_training(self.directory, IDENTITY, self.schedule, forbidden)

    def test_concurrent_process_does_not_train(self):
        def build():
            process = subprocess.run(_worker_command("--lock-probe", str(self.directory),
                                     repr(self.schedule.deadline_unix)), capture_output=True, timeout=45)
            self.assertEqual(process.returncode, 31, process.stderr.decode(errors="replace"))
            return Example().build()

        self.assertEqual(run_training(self.directory, IDENTITY, self.schedule, build).step, 8)

    def supervised(self, action, **kwargs):
        command = _worker_command(action, str(self.directory),
                                  repr(self.schedule.deadline_unix))
        return supervise_training(command, self.directory, IDENTITY, self.schedule, **kwargs)

    def test_supervisor_recovers_after_real_unexpected_exit(self):
        self.assertEqual(self.supervised("--supervised-crash", remaining_budget=lambda: True), 0)
        cached = run_training(self.directory, IDENTITY, self.schedule, forbidden)
        self.assertEqual(cached.step, 8)
        self.assertTrue(cached.cached)
        self.assertEqual(cached.replay_count, 1)
        self.assertTrue((self.directory / "supervised-restart.json").is_file())

    def test_supervisor_stops_on_normal_failure(self):
        self.assertEqual(self.supervised("--supervised-normal", remaining_budget=forbidden), 17)
        self.assertFalse((self.directory / "supervised-restart.json").exists())

    def test_supervisor_missing_checkpoint_is_blocked(self):
        with self.assertRaisesRegex(CheckpointError, "launch marker"):
            self.supervised("--supervised-no-state", remaining_budget=forbidden)

    def test_supervisor_needs_remaining_budget_and_claims_only_one_restart(self):
        with self.assertRaises(SimulatedCrash):
            self.run_example(Example(crash_step=5))
        crashed = 0xc0000005 if os.name == "nt" else -signal.SIGKILL
        with patch("training_checkpoint._run_child", return_value=crashed) as child:
            self.assertEqual(self.supervised("--supervised-crash", remaining_budget=lambda: False), crashed)
            child.assert_called_once()
        with patch("training_checkpoint._run_child", side_effect=[crashed, 0]) as child:
            self.assertEqual(self.supervised("--supervised-crash", remaining_budget=lambda: True), 0)
            self.assertEqual(child.call_count, 2)
        with patch("training_checkpoint._run_child", return_value=crashed) as child:
            self.assertEqual(self.supervised("--supervised-crash", remaining_budget=forbidden), crashed)
            child.assert_called_once()

    def test_supervisor_respects_cancellation_and_timeout(self):
        with patch("training_checkpoint.subprocess.Popen") as popen:
            self.assertEqual(self.supervised("--supervised-crash", remaining_budget=forbidden,
                                             cancelled=lambda: True), 130)
            popen.assert_not_called()
            process = popen.return_value
            process.wait.side_effect = [subprocess.TimeoutExpired("training", 1), -15]
            process.poll.return_value = None
            self.assertEqual(self.supervised("--supervised-crash", remaining_budget=forbidden), 124)
            popen.assert_called_once()
            process.terminate.assert_called_once()


def native_exit():
    if os.name == "nt":
        os._exit(-1073741819)  # Windows access violation exit status.
    os.kill(os.getpid(), signal.SIGKILL)


def supervised_worker(action, path, schedule):
    resume_only = os.getenv("AUTORESEARCH_TRAINING_RESUME_ONLY") == "1"
    if action == "--supervised-no-state":
        native_exit()
    try:
        example = Example(crash_step=None if resume_only else 5)
        result = run_training(path, IDENTITY, schedule, example.build, resume_only=resume_only)
        if result.step != 8 or example.calls != [4, 5, 6, 7, 8]:
            raise AssertionError("The original committed steps must be skipped")
    except SimulatedCrash:
        if action == "--supervised-normal":
            os._exit(17)
        native_exit()


def _cli(argv):
    action, path, deadline = argv
    schedule = CheckpointSchedule(8, 3, float(deadline), True)
    if action == "--crash":
        run_training(path, IDENTITY, schedule, Example(crash_step=5, hard_exit=True).build)
    elif action == "--lock-probe":
        try:
            run_training(path, IDENTITY, schedule, forbidden)
        except CheckpointError as exc:
            if "exclusive checkpoint lock" in str(exc):
                sys.exit(31)
            raise
    else:
        supervised_worker(action, path, schedule)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        _cli(sys.argv[1:])
    else:
        unittest.main()
