"""One managed, budget-gated Stage-0a job for the four frozen baselines."""

import time

START_WALL = time.monotonic()
START_CPU = time.process_time()

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import traceback


class BudgetStop(Exception):
    pass


class ScientificCrash(Exception):
    pass


class Clock:
    def __init__(self, cfg):
        self.cfg = cfg
        self.timing_deadline = None

    @staticmethod
    def now():
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        return (
            time.monotonic() - START_WALL,
            time.process_time() - START_CPU + children.ru_utime + children.ru_stime,
        )

    @classmethod
    def since(cls, start):
        return [end - begin for end, begin in zip(cls.now(), start)]

    def remaining(self):
        limits = (self.cfg["program_wall_limit_s"], self.cfg["program_cpu_limit_s"])
        return [limit - used for used, limit in zip(self.now(), limits)]

    def guard(self):
        wall, cpu = self.remaining()
        if min(wall, cpu) <= 4:
            raise BudgetStop("program_wall_or_cpu_limit")
        if self.timing_deadline is not None and self.now()[0] >= self.timing_deadline:
            raise BudgetStop("timing_deadline_before_required_checkpoint")


def finite(value, message):
    if not np.isfinite(value).all():
        raise ScientificCrash(message)


def load_deps(evidence):
    pins = {
        "gymnasium": ("gymnasium", "0.29.1"),
        "mujoco": ("mujoco", "2.3.7"),
        "glfw": ("glfw", "2.7.0"),
        "OpenGL": ("PyOpenGL", "3.1.7"),
        "absl": ("absl-py", "2.1.0"),
        "farama_notifications": ("farama-notifications", "0.0.4"),
        "cloudpickle": ("cloudpickle", "3.0.0"),
        "etils": ("etils", "1.9.4"),
    }
    missing = [
        f"{dist}=={version}"
        for module, (dist, version) in pins.items() if importlib.util.find_spec(module) is None
    ]
    evidence["missing_packages"] = missing
    if missing:
        target = (Path(__file__).resolve().parent / ".probe_deps").resolve()
        target.mkdir(parents=True, exist_ok=True)
        install = [
            sys.executable, "-m", "pip", "--disable-pip-version-check",
            "install", "--no-deps",
            "--only-binary=:all:", "--timeout", "30", "--retries", "3",
            "--target", str(target), *missing,
        ]
        proc = subprocess.run(install, check=False, capture_output=True, timeout=180, text=True)
        if proc.returncode:
            install_tsinghua = [
                sys.executable, "-m", "pip", "--disable-pip-version-check",
                "install", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--no-deps",
                "--only-binary=:all:", "--timeout", "30", "--retries", "3",
                "--target", str(target), *missing,
            ]
            proc = subprocess.run(install_tsinghua, check=False, capture_output=True, timeout=180, text=True)
        evidence["dependency_install"] = {
            "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
        }
        if proc.returncode:
            raise RuntimeError("isolated remote dependency installation failed")
        sys.path.insert(0, str(target))


def save(path, record, clock):
    wall, cpu = clock.now()
    record["cost"]["process_wall_seconds"] = wall
    record["cost"]["process_cpu_seconds_with_children"] = cpu
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def seed_plan(cfg):
    plans = {}
    for index, (task, spec) in enumerate(cfg["tasks"].items()):
        base = cfg["eval_seed_base"] + 1000 * index
        root = spec["probe_seed"]
        plans[task] = {
            "training_reset_and_init": root,
            "prefill_noise": root + 4000,
            "online_policy_noise": root + 5000,
            "training_imagination_noise": root + 6000,
            "training_replay_sampler": root + 7000,
            "condition_noise": {str(s): root + 20000 + s for s in cfg["diagnostic_steps"]},
            "fixed_state_replay": {str(s): root + 120000 + s for s in cfg["diagnostic_steps"]},
            "eval_resets": list(range(base, base + cfg["eval_episodes"])),
            "random_action_noise": list(range(base + 10000, base + 10000 + cfg["eval_episodes"])),
        }
        stream = plans[task]
        allocated = (
            [x for x in stream.values() if isinstance(x, int)]
            + stream["eval_resets"] + stream["random_action_noise"]
            + list(stream["condition_noise"].values()) + list(stream["fixed_state_replay"].values())
        )
        lo, hi = cfg["holdout_reserved_range"]
        if len(set(allocated)) != len(allocated) or any(lo <= s <= hi for s in allocated):
            raise ValueError("frozen seed allocation collision or holdout leakage")
    return plans


def gpu_rng(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def reset(env, seed=None):
    obs, _ = env.reset(seed=seed)
    finite(obs, "nonfinite simulator reset")
    return obs


def step(env, action):
    finite(action, "nonfinite action")
    obs, reward, terminated, truncated, _ = env.step(action)
    finite(obs, "nonfinite simulator observation")
    finite(reward, "nonfinite simulator reward")
    finite(env.unwrapped.data.qpos, "invalid simulator qpos")
    finite(env.unwrapped.data.qvel, "invalid simulator qvel")
    return obs, float(reward), terminated, truncated


class Replay:
    def __init__(self, cfg, spec):
        capacity = 2 * cfg["max_steps"] + 2
        self.data = [
            np.empty((capacity, spec["obs_dim"]), np.float32),
            np.empty((capacity, spec["action_dim"]), np.float32),
            np.empty(capacity, np.float32),
            np.empty(capacity, np.float32),
            np.empty(capacity, np.bool_),
        ]
        self.size, self.length = 0, cfg["seq_len"]

    def add(self, row):
        for target, value in zip(self.data, row):
            target[self.size] = value
        self.size += 1

    def sample(self, count, rng):
        starts = rng.integers(0, self.size - self.length + 1, size=count)
        indices = starts[None, :] + np.arange(self.length)[:, None]
        return [torch.as_tensor(x[indices], device="cuda") for x in self.data]


def evaluate(learner, env, seed, noise_seed, clock, counts, limit=None):
    policy_rng = None if learner is not None else np.random.default_rng(noise_seed)
    obs = reset(env, seed)
    action = torch.zeros(1, env.action_space.shape[0], device="cuda") if learner else None
    state = learner.world.initial(1) if learner else None
    first, total = True, 0.0
    while True:
        clock.guard()
        if learner is not None:
            action, state = learner.act(obs, state, action, first, None)
            applied = action[0].cpu().numpy()
        else:
            applied = policy_rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
        obs, reward, terminated, truncated = step(env, applied)
        total += reward
        counts[0] += 1
        if terminated or truncated:
            finite(total, "nonfinite evaluation return")
            return total
        if limit is not None and counts[0] >= limit:
            return None
        first = False


def fixed_starts(run, train_step):
    learner = run.learner
    with torch.no_grad():
        if train_step == 0:
            obs = torch.as_tensor(run.initial_obs, device="cuda", dtype=torch.float32)[None]
            initial = learner.world.initial(1)
            state, _ = learner.world.observe_encoded(
                initial, run.zero_gpu, learner.world.encode(symlog(obs)),
                torch.ones(1, device="cuda", dtype=torch.bool), None,
            )
            return learner.world.features(state).repeat(run.cfg["diagnostic_batch"], 1)
        seed = run.seeds["fixed_state_replay"][str(train_step)]
        obs, action, _, cont, first = run.replay.sample(run.cfg["diagnostic_batch"], np.random.default_rng(seed))
        state = learner.world.initial(obs.shape[1])
        selected = learner.world.initial(obs.shape[1])
        valid = torch.zeros(obs.shape[1], device="cuda", dtype=torch.bool)
        for obs_encoded, act, live, start in zip(learner.world.encode(symlog(obs)), action, cont, first):
            state, _ = learner.world.observe_encoded(state, act, obs_encoded, start, None)
            selected = tuple(torch.where(live[:, None].bool(), x, y) for x, y in zip(state, selected))
            valid |= live.bool()
        if not bool(valid.all()):
            raise RuntimeError("diagnostic replay supplied an all-terminal sequence")
        return learner.world.features(selected).detach()


def diagnose(run, train_step, output):
    learner, cfg = run.learner, run.cfg
    starts = fixed_starts(run, train_step)
    output["fixed_state_sha256"] = hashlib.sha256(starts.cpu().numpy().tobytes()).hexdigest()
    gen = gpu_rng(run.seeds["condition_noise"][str(train_step)])
    mean, m2 = None, 0.0
    params = tuple(learner.actor.parameters())
    with frozen(learner.world):
        for n in range(1, cfg["diagnostic_repeats"] + 1):
            run.clock.guard()
            loss, _, _, _ = learner.imagine(starts, run.arm, gen, update_scale=False)
            if not bool(loss.isfinite()):
                output["nonfinite_objectives"] += 1
                raise ScientificCrash("nonfinite actor diagnostic objective")
            vector = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])
            norm = float(torch.linalg.vector_norm(vector))
            if not math.isfinite(norm):
                output["nonfinite_gradient_norms"] += 1
                raise ScientificCrash("nonfinite actor diagnostic gradient norm")
            output["preclip_norms"].append(norm)
            output["finite_over_100"] += int(norm > cfg["gradient_spike_norm"])
            output["would_clip"] += int(norm > cfg["grad_clip"])
            if mean is None:
                mean = vector.clone()
            else:
                delta = vector - mean
                mean.add_(delta / n)
                m2 += float(torch.dot(delta, vector - mean))
    output["trace_sample_variance"] = m2 / (cfg["diagnostic_repeats"] - 1)
    output["peak_gradient_norm"] = max(output["preclip_norms"])


class Run:
    def __init__(self, cfg, task, arm, spec, seeds, clock, log):
        self.cfg, self.arm, self.seeds, self.clock, self.log = cfg, arm, seeds, clock, log
        self.train_env, self.eval_env = gym.make(task), gym.make(task)
        init_seed = seeds["training_reset_and_init"]
        torch.manual_seed(init_seed)
        self.learner = Learner(cfg, spec, "cuda")
        self.log["initial_parameters_sha256"] = hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes()
                     for module in (self.learner.world, self.learner.actor, self.learner.critic)
                     for p in module.parameters()),
        ).hexdigest()
        self.policy_rng = gpu_rng(seeds["online_policy_noise"])
        self.imagine_rng = gpu_rng(seeds["training_imagination_noise"])
        self.prefill_rng = np.random.default_rng(seeds["prefill_noise"])
        self.replay_rng = np.random.default_rng(seeds["training_replay_sampler"])
        self.replay = Replay(cfg, spec)
        self.zero = np.zeros(spec["action_dim"], np.float32)
        self.zero_gpu = torch.zeros(1, spec["action_dim"], device="cuda")
        self.obs = self.initial_obs = reset(self.train_env, init_seed)
        self.log["initial_observation_sha256"] = hashlib.sha256(self.obs.tobytes()).hexdigest()
        self.start_episode()

    def start_episode(self):
        self.previous, self.state, self.first = self.zero_gpu, self.learner.world.initial(1), True
        self.replay.add((self.obs, self.zero, 0., 1., True))

    def close(self):
        self.train_env.close()
        self.eval_env.close()

    def advance(self, stop, persist, after_block):
        first_step = self.log["steps"]
        for lower in range(first_step, stop, 1024):
            upper = min(lower + 1024, stop)
            begin = self.clock.now()
            durations = {key: [0., 0.] for key in ("policy", "simulation", "update")}
            before = len(self.log["update_norms"])
            try:
                for step_index in range(lower + 1, upper + 1):
                    self.clock.guard()
                    start = self.clock.now()
                    policy, self.state = self.learner.act(
                        self.obs, self.state, self.previous, self.first, self.policy_rng,
                    )
                    if step_index <= self.cfg["prefill"]:
                        action = self.prefill_rng.uniform(-1, 1, self.zero.shape).astype(np.float32)
                        self.previous = torch.as_tensor(action, device="cuda")[None]
                    else:
                        action = policy[0].cpu().numpy()
                        self.previous = policy
                    self.add_elapsed(durations["policy"], start)
                    start = self.clock.now()
                    self.obs, reward, terminated, truncated = step(self.train_env, action)
                    self.log["steps"] = step_index
                    self.replay.add((self.obs, action, reward, float(not terminated), False))
                    self.first = False
                    if terminated or truncated:
                        self.obs = reset(self.train_env)
                        self.start_episode()
                    self.add_elapsed(durations["simulation"], start)
                    stride = self.cfg["batch_size"] * self.cfg["seq_len"] // self.cfg["train_ratio"]
                    if step_index > self.cfg["prefill"] and (step_index - self.cfg["prefill"]) % stride == 0:
                        start = self.clock.now()
                        self.log["update_attempts"] += 1
                        batch = self.replay.sample(self.cfg["batch_size"], self.replay_rng)
                        self.log["update_norms"].append(self.learner.train(batch, self.arm, self.imagine_rng))
                        self.add_elapsed(durations["update"], start)
            finally:
                end = self.log["steps"]
                measures = {
                    "first_step": lower, "last_step": end, "steps": end - lower,
                    "updates": len(self.log["update_norms"]) - before,
                    "elapsed_wall_cpu_seconds": self.clock.since(begin), "component_wall_cpu_seconds": durations,
                    "phase": "prefill" if upper <= self.cfg["prefill"] else "steady",
                }
                if end > lower:
                    measures["fps"] = measures["steps"] / measures["elapsed_wall_cpu_seconds"][0]
                self.log["blocks"].append(measures)
                persist()
            after_block()

    def add_elapsed(self, total, start):
        for axis, delta in enumerate(self.clock.since(start)):
            total[axis] += delta

    def checkpoint(self, train_step, persist):
        info = {"episodes": [], "evaluation_steps": [0], "complete": False}
        self.log["checkpoints"][str(train_step)] = info
        begin = self.clock.now()
        try:
            for seed, noise in zip(self.seeds["eval_resets"], self.seeds["random_action_noise"]):
                episode = {"reset_seed": seed, "random_action_seed": noise}
                info["episodes"].append(episode)
                episode["policy_return"] = evaluate(self.learner, self.eval_env, seed, noise, self.clock, info["evaluation_steps"])
                episode["random_return"] = evaluate(None, self.eval_env, seed, noise, self.clock, info["evaluation_steps"])
                episode["paired_difference"] = episode["policy_return"] - episode["random_return"]
            info["complete"] = True
        finally:
            info["evaluation_wall_cpu_seconds"] = self.clock.since(begin)
            persist()
        begin = self.clock.now()
        diagnostic = {
            "preclip_norms": [], "finite_over_100": 0, "would_clip": 0, "clipping_applied": 0,
            "nonfinite_objectives": 0, "nonfinite_gradient_norms": 0,
            "fixed_state_source": "one training initial posterior mode repeated 16 times"
            if train_step == 0 else "fixed live posterior modes from training replay",
        }
        info["diagnostic"] = diagnostic
        try:
            diagnose(self, train_step, diagnostic)
        finally:
            info["diagnostic_wall_cpu_seconds"] = self.clock.since(begin)
            persist()


def preflight(cfg, record):
    out = record["preflight"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA device is required")
    props = torch.cuda.get_device_properties(0)
    out["hardware"] = {
        "name": props.name, "total_memory_bytes": props.total_memory, "capability": list(torch.cuda.get_device_capability()),
        "uuid": str(getattr(props, "uuid", "")), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "numpy": np.__version__,
        "gymnasium": gym.__version__, "mujoco": mujoco.__version__, "python": sys.version,
        "default_dtype": str(torch.get_default_dtype()), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32, "amp": False,
    }
    for task, spec in cfg["tasks"].items():
        env = gym.make(task)
        try:
            obs = reset(env, spec["probe_seed"])
            if (
                obs.shape != (spec["obs_dim"],) or env.action_space.shape != (spec["action_dim"],)
                or not math.isclose(env.unwrapped.dt, spec["dt"], rel_tol=0, abs_tol=1e-12)
                or not np.all(env.action_space.low == -1) or not np.all(env.action_space.high == 1)
            ):
                raise RuntimeError(f"{task}: environment specification mismatch")
            signature = {
                "action_dim": spec["action_dim"], "obs_dim": spec["obs_dim"], "max_steps": cfg["max_steps"],
                "action_limit": 1.0, "control_hz": 1 / env.unwrapped.dt,
            }
            configs = {arm: dict(signature) for arm in cfg["method_order"]}
            out["tasks"][task] = {
                "scope": env.spec.id, "measured_dt": env.unwrapped.dt,
                "episode_limit": env.spec.max_episode_steps, "arm_configs": configs,
                "five_key_parity": assert_arm_parity(configs),
                "initial_observation_sha256": hashlib.sha256(obs.tobytes()).hexdigest(),
                "t0_information": "official reset observation only, zero previous action and latent state",
            }
        finally:
            env.close()
    record["distribution_checks"] = distribution_checks("cuda")
    if not all(item["passed"] for item in record["distribution_checks"].values()):
        raise RuntimeError("shared action distribution or isolation preflight failed")
    torch.cuda.synchronize()
    out["passed"] = True


def sim_speed(cfg, record, clock):
    for task, spec in cfg["tasks"].items():
        env = gym.make(task)
        try:
            reset(env, spec["probe_seed"])
            rng = np.random.default_rng(record["seeds"][task]["prefill_noise"])
            begin = clock.now()
            for _ in range(512):
                clock.guard()
                action = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
                _, _, terminated, truncated = step(env, action)
                if terminated or truncated:
                    reset(env)
            entry = record["timing"]["simulator"][task] = {
                "steps": 512, "elapsed_wall_cpu_seconds": clock.since(begin),
                "purpose": "separate environment timing, outside all training and evaluation trajectories",
            }
            torch.manual_seed(spec["probe_seed"])
            learner = Learner(cfg, spec, "cuda")
            seeds = record["seeds"][task]
            for evaluator, reference in (("policy", learner), ("uniform", None)):
                sample = [0]
                begin = clock.now()
                for seed, noise in zip(seeds["eval_resets"], seeds["random_action_noise"]):
                    evaluate(reference, env, seed, noise, clock, sample, limit=256)
                    if sample[0] >= 256:
                        break
                entry[evaluator + "_evaluation_timing"] = {
                    "steps": sample[0], "elapsed_wall_cpu_seconds": clock.since(begin),
                }
        finally:
            env.close()


def projection(cfg, record, clock):
    runs = [run for arms in record["runs"].values() for run in arms.values()]
    steady = [b for r in runs for b in r["blocks"] if b["phase"] == "steady" and b["updates"] >= 16]
    checks = [p for r in runs for p in r["checkpoints"].values() if p["complete"]]
    updates = sum(b["updates"] for b in steady)
    timing = record["timing"]
    if not steady or not checks or updates < cfg["timing_min_steady_updates"]:
        raise BudgetStop("insufficient_steady_updates_or_evaluation_timing")
    stride = cfg["batch_size"] * cfg["seq_len"] // cfg["train_ratio"]
    limits, prediction = clock.remaining(), []
    for axis in range(2):
        costs = {part: max(b["component_wall_cpu_seconds"][part][axis] / b[unit] for b in steady)
                 for part, unit in (("policy", "steps"), ("simulation", "steps"), ("update", "updates"))}
        costs["update_block_overhead"] = max(
            max(0., b["elapsed_wall_cpu_seconds"][axis] -
                sum(x[axis] for x in b["component_wall_cpu_seconds"].values())) / b["steps"] for b in steady
        )
        eval_step = max(p["evaluation_wall_cpu_seconds"][axis] / p["evaluation_steps"][0] for p in checks)
        diag = max(p["diagnostic_wall_cpu_seconds"][axis] for p in checks)
        remaining = 0.
        details = []
        for task, arms in record["runs"].items():
            sim = timing["simulator"][task]
            sim_rate = max(costs["simulation"], sim["elapsed_wall_cpu_seconds"][axis] / sim["steps"])
            ep_limit = record["preflight"]["tasks"][task]["episode_limit"]
            eval_rates = []
            for reference in ("policy", "uniform"):
                measured = sim[reference + "_evaluation_timing"]
                eval_rates.append(max(eval_step, measured["elapsed_wall_cpu_seconds"][axis] / measured["steps"]))
            for arm, run in arms.items():
                steps = cfg["max_steps"] - run["steps"]
                expected_updates = (cfg["max_steps"] - cfg["prefill"]) // stride
                left_updates = expected_updates - len(run["update_norms"])
                left_points = len(cfg["eval_steps"]) - sum(
                    p["complete"] and p.get("diagnostic", {}).get("trace_sample_variance") is not None
                    for p in run["checkpoints"].values()
                )
                # A changed policy can survive to the official time limit on every reset.
                point_cost = cfg["eval_episodes"] * ep_limit * sum(eval_rates) + diag
                variable = (
                    steps * (costs["policy"] + sim_rate + costs["update_block_overhead"])
                    + left_updates * costs["update"] + left_points * point_cost
                )
                remaining += variable
                details.append({"task": task, "arm": arm, "steps": steps, "updates": left_updates,
                                "checkpoints": left_points, "variable_seconds": variable})
        forecast = cfg["timing_relative_reserve"] * remaining + cfg["timing_fixed_reserve_s"]
        prediction.append({"resource": ("wall", "cpu")[axis], "remaining_limit_seconds": limits[axis],
                           "predicted_seconds": forecast, "unit_costs": costs, "by_run": details})
    timing["projections"].append(prediction)
    if any(p["predicted_seconds"] > p["remaining_limit_seconds"] for p in prediction):
        raise BudgetStop("conservative_projection_exceeds_remaining_budget")


def summarize(cfg, record):
    results = {}
    for task, runs in record["runs"].items():
        task_report = results[task] = {
            "planned_independent_seed_groups": 1, "planned_arm_runs": len(runs),
            "completed_arm_runs": sum(r["status"] == "completed" for r in runs.values()),
            "started_arm_runs": sum(r["status"] != "unmeasured" for r in runs.values()),
            "scientific_crashes": sum(r["status"] == "scientific_crash" for r in runs.values()),
            "training_seed_paired_95_ci": None, "arms": {},
        }
        task_report["valid_complete_task_seed_groups"] = int(task_report["completed_arm_runs"] == len(runs))
        task_report["missing_or_incomplete_arm_runs"] = len(runs) - task_report["completed_arm_runs"]
        endpoints = {}
        for arm, run in runs.items():
            norm = run["update_norms"]
            report = task_report["arms"][arm] = {
                "status": run["status"], "steps": run["steps"], "update_attempts": run["update_attempts"],
                "training_across_updates": {
                    "n_finite": len(norm), "peak_norm": max(norm, default=None),
                    "mean_norm": statistics.mean(norm) if norm else None,
                    "stdev_norm": statistics.stdev(norm) if len(norm) > 1 else None,
                    "n_finite_over_100": sum(n > cfg["gradient_spike_norm"] for n in norm),
                    "n_clipped": sum(n > cfg["grad_clip"] for n in norm),
                },
                "checkpoints": {},
            }
            for s in cfg["eval_steps"]:
                p = run["checkpoints"].get(str(s), {})
                paired = [e for e in p.get("episodes", []) if "paired_difference" in e]
                n, diag = len(paired), p.get("diagnostic", {})
                group = report["checkpoints"][str(s)] = {
                    "n_pairs_planned": cfg["eval_episodes"], "n_pairs": n,
                    "n_pairs_missing": cfg["eval_episodes"] - n,
                    "n_diagnostic_draws_planned": cfg["diagnostic_repeats"],
                    "n_finite_diagnostic_draws": len(diag.get("preclip_norms", [])),
                    "conditional_trace_sample_variance": diag.get("trace_sample_variance"),
                    "mean_policy_return": None, "mean_random_return": None, "mean_paired_difference": None,
                    "n_positive_difference": None, "worst_paired_reset": None,
                }
                if n == cfg["eval_episodes"]:
                    group.update(
                        mean_policy_return=statistics.mean(e["policy_return"] for e in paired),
                        mean_random_return=statistics.mean(e["random_return"] for e in paired),
                        mean_paired_difference=statistics.mean(e["paired_difference"] for e in paired),
                        n_positive_difference=sum(e["paired_difference"] > 0 for e in paired),
                        worst_paired_reset=min(paired, key=lambda e: e["paired_difference"]),
                    )
                    if s == cfg["max_steps"]:
                        endpoints[arm] = {e["reset_seed"]: e["policy_return"] for e in paired}
            floor = [report["checkpoints"][str(s)] for s in (60000, 80000)]
            report["learning_floor_pass"] = None if any(p["n_positive_difference"] is None for p in floor) else all(
                p["n_positive_difference"] >= 9 and p["mean_paired_difference"] > 0 for p in floor
            )
        if len(endpoints) == len(runs):
            for arm, returns in endpoints.items():
                strongest = max((other for other in endpoints if other != arm),
                                key=lambda other: statistics.mean(endpoints[other].values()))
                comparisons = {}
                for label, reference in (("reinforce", "reinforce"), ("strongest_other", strongest)):
                    differences = {seed: value - endpoints[reference][seed] for seed, value in returns.items()}
                    worst_seed = min(differences, key=differences.get)
                    comparisons[label] = {
                        "reference": reference, "mean_paired_difference": statistics.mean(differences.values()),
                        "by_reset_seed": differences, "worst_seed": worst_seed, "worst_difference": differences[worst_seed],
                    }
                task_report["arms"][arm]["80k_comparisons"] = comparisons
    return results


def main():
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((script_dir / "protocol.json").read_text(encoding="utf-8"))
    clock = Clock(cfg)
    runs = {
        task: {arm: {"status": "unmeasured", "steps": 0, "update_attempts": 0, "blocks": [],
                     "update_norms": [], "checkpoints": {}} for arm in cfg["method_order"]}
        for task in cfg["tasks"]
    }
    record = {
        "task_id": cfg["task_id"], "outcome": "infrastructure", "stop_reason": "preflight_in_progress",
        "cost": {"contract_cpu_seconds": 2290, "contract_gpu_seconds": cfg["gpu_seconds_budget"],
                 "program_cpu_limit_s": cfg["program_cpu_limit_s"], "program_wall_limit_s": cfg["program_wall_limit_s"]},
        "preflight": {"passed": False, "tasks": {}, "train_ratio": cfg["train_ratio"], "update_stride": 16},
        "seeds": seed_plan(cfg), "timing": {"simulator": {}, "projections": []}, "runs": runs,
    }

    def persist():
        save(args.output, record, clock)

    persist()
    run = None
    try:
        global gym, mujoco, np, torch, Learner, frozen, symlog, assert_arm_parity, distribution_checks
        load_deps(record["preflight"])
        import gymnasium as gym
        import mujoco
        import numpy as np
        import torch
        from dreamer import Learner, frozen, symlog
        from distribution_checks import distribution_checks
        from tier1_harness import assert_arm_parity

        preflight(cfg, record)
        record["timing"]["start_wall_cpu_seconds"] = clock.now()
        clock.timing_deadline = clock.now()[0] + cfg["timing_seconds_budget"]
        sim_speed(cfg, record, clock)
        scheduled = [(task, arm) for task, arms in runs.items() for arm in arms]
        timing_pair = (cfg["timing_task"], cfg["timing_arm"])
        scheduled.remove(timing_pair)
        scheduled.insert(0, timing_pair)
        for task, arm in scheduled:
            log = runs[task][arm]
            log["status"] = "started"
            begin = clock.now()
            try:
                run = Run(cfg, task, arm, cfg["tasks"][task], record["seeds"][task], clock, log)
                same_task = [s for s in runs[task].values() if s is not log and "initial_parameters_sha256" in s]
                for key in ("initial_parameters_sha256", "initial_observation_sha256"):
                    if any(other[key] != log[key] for other in same_task):
                        raise RuntimeError(f"{task}: arm initialization parity violation for {key}")
                if log["initial_observation_sha256"] != record["preflight"]["tasks"][task]["initial_observation_sha256"]:
                    raise RuntimeError(f"{task}: frozen initial reset differs from remote preflight")
                for point in cfg["eval_steps"]:
                    run.advance(point, persist, lambda: projection(cfg, record, clock) if clock.timing_deadline is None else None)
                    run.checkpoint(point, persist)
                    if (task, arm) == timing_pair and point == cfg["timing_checkpoint"]:
                        clock.guard()
                        record["timing"]["checkpoint_steps"] = point
                        record["timing"]["steady_updates"] = len(log["update_norms"])
                        record["timing"]["elapsed_wall_cpu_seconds"] = clock.since(record["timing"]["start_wall_cpu_seconds"])
                        clock.timing_deadline = None
                    if clock.timing_deadline is None and point < cfg["max_steps"]:
                        projection(cfg, record, clock)
                log["status"] = "completed"
            except BudgetStop:
                log["status"] = "budget_stopped"
                raise
            except (FloatingPointError, ScientificCrash) as exc:
                log["status"] = "scientific_crash"
                log["crash"] = {"at_step": log["steps"], "cause": str(exc)}
                raise
            except Exception:
                log["status"] = "infrastructure"
                raise
            finally:
                log["elapsed_wall_cpu_seconds"] = clock.since(begin)
                if run is not None:
                    run.close()
                    run = None
        record["outcome"], record["stop_reason"] = "completed", "frozen_schedule_finished"
    except BudgetStop as exc:
        record["outcome"], record["stop_reason"] = "completed", str(exc)
    except (FloatingPointError, ScientificCrash) as exc:
        record["outcome"], record["stop_reason"] = "completed", "scientific_crash"
        record["error"] = {"class": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()}
    except Exception as exc:
        record["outcome"], record["stop_reason"] = "infrastructure", "execution_failure"
        record["error"] = {"class": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()}
    finally:
        if "start_wall_cpu_seconds" in record["timing"] and "elapsed_wall_cpu_seconds" not in record["timing"]:
            record["timing"]["elapsed_wall_cpu_seconds"] = clock.since(record["timing"]["start_wall_cpu_seconds"])
        record["summary"] = summarize(cfg, record)
        persist()
        print(json.dumps({k: record[k] for k in ("outcome", "stop_reason", "cost")}), flush=True)


if __name__ == "__main__":
    main()
