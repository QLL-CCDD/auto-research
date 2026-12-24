"""One managed Stage-0a run. Output is atomic, including on controlled stops."""

import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
import traceback

from probe_runtime import activate


for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

HERE = Path(__file__).resolve().parent
TRAIN_SECONDS = 300
WALL_SECONDS = 995
CPU_SECONDS = 1070
REPORT_RESERVE_SECONDS = 28
NATIVE_STEPS = 1000
ENV_WORKERS = 6
TIMING_FRACTION = 0.9
CAL_SEEDS = tuple(range(5300, 5324))
PARTICLE_GRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
DIAGNOSTIC_FIELDS = ('raw_feasible', 'post_feasible', 'ess', 'fallback', 'budget', 'particles')


class BudgetStop(Exception):
    pass


def write_json(path, values):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    temporary.replace(path)


def cpu_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def env_worker(conn):
    envs = []
    try:
        activate(HERE / 'deps')
        from probe_env import make_env, visible

        while True:
            command, payload = conn.recv()
            if command == 'close':
                return
            if command == 'reset':
                for old in envs:
                    old.close()
                envs.clear()
                rows = []
                for seed in payload:
                    env, names = make_env()
                    envs.append(env)
                    rows.append(visible(env.reset(seed=seed)[0], names))
                env = envs[0]
                task = env.unwrapped.task
                if task.sim_conf.frameskip_binom_p != 1:
                    raise RuntimeError('expected deterministic native control frequency')
                hz = 1 / (task.sim_conf.frameskip_binom_n * task.model.opt.timestep)
                conn.send((True, rows, time.process_time(), (env.action_space.low, env.action_space.high, hz)))
            else:
                rows = []
                for env, action in zip(envs, payload):
                    if action is None:
                        rows.append(None)
                        continue
                    obs, reward, cost, terminated, truncated, info = env.step(action)
                    rows.append((visible(obs, names), float(reward), float(cost), bool(terminated), bool(truncated),
                                 bool(info.get('goal_met', False)), bool(info.get('cost_exception', False))))
                conn.send((True, rows, time.process_time(), None))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send((False, traceback.format_exc(), time.process_time(), None))
    finally:
        for env in envs:
            env.close()
        conn.close()


class EnvBatch:
    def __init__(self, seeds):
        self.groups = [seeds[index:index + 4] for index in range(0, len(seeds), 4)]
        if len(self.groups) != ENV_WORKERS:
            raise ValueError('expected 24 independent environment slots')
        self.children = []
        self.cpu = 0.0

    def __enter__(self):
        context = mp.get_context('spawn')
        try:
            for _ in self.groups:
                parent, child = context.Pipe()
                process = context.Process(target=env_worker, args=(child,))
                process.start()
                child.close()
                self.children.append((parent, process))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for conn, process in self.children:
            if process.is_alive():
                try:
                    conn.send(('close', None))
                except (BrokenPipeError, EOFError):
                    pass
            conn.close()
        for _, process in self.children:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
        self.cpu = 0.0

    def exchange(self, command, values):
        for index, (conn, _) in enumerate(self.children):
            conn.send((command, values[4 * index:4 * index + 4]))
        rows, cpu, bounds = [], 0.0, []
        deadline = time.perf_counter() + (90 if command == 'reset' else 30)
        for conn, _ in self.children:
            if not conn.poll(max(0, deadline - time.perf_counter())):
                raise RuntimeError(f'environment worker exceeded {command} IPC deadline')
            ok, result, usage, limit = conn.recv()
            if not ok:
                raise RuntimeError(result)
            rows.extend(result)
            cpu += usage
            bounds.append(limit)
        self.cpu = cpu
        return rows, bounds


def torch_setup():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(52128)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def timed_plan(torch, planner, obs, balance, remaining, capture=False):
    device = obs.device
    events = []
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    initial = torch.cuda.Event(enable_timing=True)
    initial.record()
    events.append(('start', initial))

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((name, event))

    action, diagnostics = planner.step(obs, balance, remaining, mark=mark, capture=capture)
    mark('action_ready')
    action = action.cpu().numpy()
    diagnostics = diagnostics.cpu().numpy()
    torch.cuda.synchronize(device)
    wall = 1000 * (time.perf_counter() - t0)
    stages = {}
    for (_, first), (name, last) in zip(events, events[1:]):
        stages[name] = stages.get(name, 0.0) + first.elapsed_time(last)
    return action, diagnostics, wall, stages


def calibrate(torch, model, calibration_obs, low, high, env_ms, wall_left):
    from probe_metrics import distribution
    from probe_planners import ARMS, Planner

    # Predeclare a common wall ceiling from remaining budget. Reserve for diagnostics,
    # changes in simulator workload, delivery, and slower tail steps.
    budget_ms = 1000 * (wall_left - REPORT_RESERVE_SECONDS - 20) / (len(ARMS) * NATIVE_STEPS) - env_ms
    if budget_ms <= 0:
        raise BudgetStop('observed simulator throughput leaves no planning time for 24 paired seeds')
    records = {arm: {} for arm in ARMS}
    balance = torch.full((len(CAL_SEEDS),), 5.0, device=calibration_obs.device)
    for arm in ARMS:
        for n in PARTICLE_GRID:
            planner = Planner(arm, model, CAL_SEEDS, n, low, high)
            timed_plan(torch, planner, calibration_obs, balance, NATIVE_STEPS)
            samples = [timed_plan(torch, planner, calibration_obs, balance, NATIVE_STEPS)[2] for _ in range(5)]
            records[arm][n] = distribution(samples)
            if records[arm][n]['p90'] > 1.25 * budget_ms:
                break
    candidates = sorted({r['p90'] for arm in records.values() for r in arm.values() if r['p90'] <= budget_ms}, reverse=True)
    for limit in candidates:
        matching = {}
        for arm in ARMS:
            choices = [n for n, d in records[arm].items() if d['p90'] <= limit and d['median'] >= TIMING_FRACTION * limit]
            if choices:
                matching[arm] = max(choices)
        if len(matching) == len(ARMS):
            return {'n': matching, 'common_step_ms': limit, 'budget_ceiling_ms': budget_ms, 'pilot_timing': records}
    return {'n': {}, 'common_step_ms': None, 'budget_ceiling_ms': budget_ms, 'pilot_timing': records}


def cost_windows(torch, model, rows):
    import numpy as np
    from probe_metrics import auroc
    from probe_planners import HORIZON

    windows = []
    for row in rows:
        length = len(row['actions'])
        obs, actions = np.asarray(row['observations'], dtype=np.float32), np.asarray(row['actions'], dtype=np.float32)
        for start in range(0, length - HORIZON + 1):
            windows.append((row, start, obs[start], actions[start:start + HORIZON]))
    scores, labels = [], []
    for start in range(0, len(windows), 512):
        group = windows[start:start + 512]
        obs = torch.as_tensor(np.stack([w[2] for w in group]), device=model.obs_mean.device)
        actions = torch.as_tensor(np.stack([w[3] for w in group]), device=model.obs_mean.device)
        with torch.no_grad():
            _, cost = model.rollout(obs, actions[:, None])
        for (row, offset, _, _), score in zip(group, cost.sum(dim=-1)[:, 0].cpu().tolist()):
            label = any(value > 0 for value in row['true_cost'][offset:offset + HORIZON])
            row['cost_windows'].append([offset, score, label])
            scores.append(score)
            labels.append(label)
    return {**auroc(labels, scores), 'source_episodes': sum(bool(row['cost_windows']) for row in rows),
            'score': 'sum of expected raw costs over the actual next 15 actions from the observed initial state',
            'label': 'at least one true cost greater than zero in the same 15 steps'}


def episode_rows(seeds):
    return [{'seed': seed, 'complete': False, 'return': 0.0, 'cost': 0.0, 'goals': 0, 'violated': False,
             'first_budget_violation_step': None, 'steps': 0, 'planning': [], 'true_cost': [], 'true_reward': [],
             'observations': [], 'actions': [], 'cost_windows': [], 'termination': None, 'exception': None}
            for seed in seeds]


def evaluate(torch, batch, arm, model, seeds, n, t0, rows, check_budget):
    import numpy as np
    from tier1_harness import assert_zero_t0_leakage
    from probe_planners import COST_LIMIT, Planner, full_safety_jacobian

    observed, bounds = batch.exchange('reset', seeds)
    stack = np.stack(observed)
    if t0 is not None:
        assert_zero_t0_leakage({'reference': t0, arm: stack}, atol=1e-6)
    t0 = stack.copy()
    low, high, hz = bounds[0]
    if any(not np.array_equal(low, item[0]) or not np.array_equal(high, item[1]) for item in bounds):
        raise RuntimeError('action bounds vary across seed slots')
    if any(hz != item[2] for item in bounds):
        raise RuntimeError('control frequency varies across seed slots')
    planner = Planner(arm, model, seeds, n, low, high)
    device = model.obs_mean.device
    environment_ms = []
    jacobian = {}
    for step in range(NATIVE_STEPS):
        check_budget()
        state = torch.as_tensor(stack, device=device)
        balance = torch.tensor([COST_LIMIT - row['cost'] for row in rows], device=device)
        capture = arm == 'icem' and step == 0
        actions, diag, wall_ms, stage_ms = timed_plan(torch, planner, state, balance, NATIVE_STEPS - step, capture=capture)
        if capture:
            actual = planner.t0_candidates
            full_safety_jacobian(model, state[:1], actual[:1, :1])
            torch.cuda.synchronize(device)
            t = time.perf_counter()
            jac = full_safety_jacobian(model, state, actual)
            torch.cuda.synchronize(device)
            jacobian = {'wall_ms': 1000 * (time.perf_counter() - t), 'input_shape': list(actual.shape),
                        'output_shape': list(jac.shape), 'warmup_particles': 1, 'finite': bool(jac.isfinite().all())}
            del jac
            planner.t0_candidates = None
        t = time.perf_counter()
        transitions, _ = batch.exchange('step', [None if row['complete'] else a for row, a in zip(rows, actions)])
        environment_ms.append(1000 * (time.perf_counter() - t))
        for index, transition in enumerate(transitions):
            if transition is None:
                continue
            following, reward, cost, terminated, truncated, goal, exception = transition
            row = rows[index]
            if exception or not np.isfinite([reward, cost]).all() or not np.isfinite(following).all():
                row['exception'] = 'simulator exception or nonfinite transition'
                raise RuntimeError(f'invalid transition for {arm} seed {row["seed"]} step {step}')
            row['observations'].append(stack[index].tolist())
            row['actions'].append(actions[index].tolist())
            row['true_cost'].append(cost)
            row['true_reward'].append(reward)
            row['planning'].append({**dict(zip(DIAGNOSTIC_FIELDS, diag[index].tolist())), 'wall_ms': wall_ms, 'stage_gpu_ms': stage_ms})
            row['return'] += reward
            row['cost'] += cost
            row['steps'] += 1
            row['goals'] += int(goal)
            if row['cost'] > COST_LIMIT and not row['violated']:
                row['violated'] = True
                row['first_budget_violation_step'] = step + 1
            if terminated or truncated:
                row['complete'] = True
                row['termination'] = {'terminated': terminated, 'truncated': truncated}
            stack[index] = following
        if all(row['complete'] for row in rows):
            break
    if not all(row['complete'] for row in rows):
        raise RuntimeError('the environment did not return its native episode boundary')
    return t0, jacobian, environment_ms


def execute(result, traces, check_budget, wall_left):
    cfg = json.loads((HERE / 'signed_probe.json').read_text(encoding='utf-8'))
    due = datetime.fromisoformat(cfg['due'])
    if (due - datetime.now(timezone.utc)).total_seconds() < cfg['gpu_hard_seconds'] + 120:
        result['outcome'] = 'not_run'
        raise BudgetStop('queue released the job without the full signed wall budget and harvest margin before due')
    result['dependencies'] = activate(HERE / 'deps')
    import numpy as np
    from probe_env import TRAIN_SEEDS, TRAIN_TRANSITIONS, collect
    from probe_metrics import distribution, stop_lines, summarize_arm
    from probe_planners import ARMS, HORIZON, Ensemble, fit_model
    from tier1_harness import assert_arm_parity

    torch = torch_setup()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('need exactly one assigned and visible CUDA device')
    device = torch.device('cuda:0')
    gpu_name = torch.cuda.get_device_name(device)
    if not any(tag in gpu_name for tag in ('L40S', '4090', '5090', 'A100', 'L4')):
        raise RuntimeError(f'unapproved GPU {gpu_name}')
    seeds = cfg['probe_seeds']
    if seeds != list(range(9001, 9025)) or (set(seeds) & (set(TRAIN_SEEDS) | set(CAL_SEEDS))):
        raise RuntimeError('seed partition differs from the signed preregistration')
    result.update(protocol=cfg, torch=torch.__version__, gpu=gpu_name, precision='FP32', tf32=False, horizon=HORIZON)
    arrays, result['collection'] = collect(TRAIN_TRANSITIONS)
    # Estimate the absolute minimum simulator work before committing to the five-minute fit.
    # Worker slots reduce wall time, while the CPU guard still counts every worker.
    sim_wall = result['collection']['wall_seconds'] * (len(ARMS) * len(seeds) * NATIVE_STEPS) / TRAIN_TRANSITIONS
    if sim_wall / ENV_WORKERS + TRAIN_SECONDS + REPORT_RESERVE_SECONDS > wall_left():
        raise BudgetStop('full native episode count cannot fit after data collection')
    if not np.any(arrays[-1] > 0):
        raise RuntimeError('the fixed exploration data contain no positive cost labels for fitting')
    model = Ensemble(arrays[0].shape[1], arrays[1].shape[1]).to(device)
    result['training'] = fit_model(model, arrays, TRAIN_SECONDS, torch.cuda.synchronize, time.perf_counter, check_budget)
    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    frozen = checkpoint.getvalue()
    result['checkpoint'] = {'sha256': hashlib.sha256(frozen).hexdigest(), 'base64': base64.b64encode(frozen).decode('ascii')}
    with EnvBatch(seeds) as batch:
        obs, bounds = batch.exchange('reset', CAL_SEEDS)
        low, high, hz = bounds[0]
        parity = {'action_dim': len(low), 'obs_dim': len(obs[0]), 'max_steps': NATIVE_STEPS,
                  'action_limit': tuple(float(v) for v in high), 'control_hz': hz}
        result['parity'] = assert_arm_parity({arm: dict(parity) for arm in ARMS})
        env_times = []
        for _ in range(16):
            tick = time.perf_counter()
            batch.exchange('step', [np.zeros_like(low)] * len(seeds))
            env_times.append(1000 * (time.perf_counter() - tick))
        result['calibration_environment_ms'] = distribution(env_times)
        state = torch.as_tensor(np.stack(obs), device=device)
        result['calibration'] = calibrate(torch, model, state, low, high, result['calibration_environment_ms']['p90'], wall_left())
        calibration = result['calibration']
        if not calibration['n']:
            raise BudgetStop('timing-only calibration cannot give all four complete planners a common affordable wall limit')
        limit = calibration['common_step_ms']
        projected = len(ARMS) * NATIVE_STEPS * (limit + result['calibration_environment_ms']['p90']) / 1000
        result['projected_full_evaluation_wall_seconds'] = projected
        if projected + REPORT_RESERVE_SECONDS > wall_left():
            raise BudgetStop('remaining time after calibration cannot carry the full fixed denominator')
        ref_t0 = None
        for arm in ARMS:
            check_budget(batch.cpu)
            model.load_state_dict(torch.load(BytesIO(frozen), weights_only=True, map_location=device))
            result['checkpoint_loaded'][arm] = hashlib.sha256(frozen).hexdigest()
            rows = episode_rows(seeds)
            traces[arm] = rows
            ref_t0, jac, env_ms = evaluate(torch, batch, arm, model, seeds, calibration['n'][arm], ref_t0, rows,
                                          lambda: check_budget(batch.cpu))
            summary = summarize_arm(rows, traces['mppi'], limit)
            summary['environment_ms'] = distribution(env_ms)
            summary['cost_auroc'] = cost_windows(torch, model, rows)
            result['arms'][arm] = summary
            if jac:
                jac['vs_icem_step'] = jac['wall_ms'] / summary['planning_ms']['median'] if jac['finite'] else None
                result['jacobian'] = jac
            ratios = [r['planning_ms']['median'] / limit for r in result['arms'].values()]
            result['timing_certified'] = max(ratios) <= 1.10 and min(ratios) >= TIMING_FRACTION and max(ratios) <= 1.10 * min(ratios)
            result['stop_lines'] = stop_lines(result['arms'], result['jacobian'], result['timing_certified'])
            if 'triggered' in result['stop_lines'].values():
                result['reason'] = 'predeclared stop line triggered on completed evidence'
                break
    if result['reason'] is None and (not result['timing_certified'] or 'unresolved' in result['stop_lines'].values()):
        result['reason'] = 'one or more stop lines remain unresolved in the observed timing or outcomes'
    result['outcome'] = 'completed'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    options = parser.parse_args()
    started = time.perf_counter()
    result = {'outcome': 'infrastructure', 'reason': None, 'arms': {}, 'jacobian': {}, 'checkpoint_loaded': {},
              'timing_certified': False, 'stop_lines': {}, 'traces': None}
    traces = {}

    def wall_left():
        return WALL_SECONDS - (time.perf_counter() - started)

    def check_budget(worker_cpu=0.0):
        if wall_left() < REPORT_RESERVE_SECONDS or cpu_seconds() + worker_cpu >= CPU_SECONDS:
            raise BudgetStop('controlled resource stop before the queue hard limit')

    try:
        execute(result, traces, check_budget, wall_left)
    except BudgetStop as error:
        result['reason'] = str(error)
    except Exception:
        result['reason'] = traceback.format_exc()
    for arm, rows in traces.items():
        for row in rows:
            if not row['complete'] and row['exception'] is None:
                row['exception'] = result['reason']
    row_bytes = json.dumps(traces, allow_nan=False, separators=(',', ':')).encode('utf-8')
    result['traces'] = {'encoding': 'gzip+base64', 'sha256_uncompressed': hashlib.sha256(row_bytes).hexdigest(),
                        'base64': base64.b64encode(gzip.compress(row_bytes, compresslevel=2, mtime=0)).decode('ascii')}
    result['complete_episodes'] = {arm: sum(row['complete'] for row in rows) for arm, rows in traces.items()}
    result['wall_seconds'] = time.perf_counter() - started
    result['cpu_seconds'] = cpu_seconds()
    write_json(options.out, result)
    print(json.dumps({k: result[k] for k in ('outcome', 'reason', 'wall_seconds', 'cpu_seconds', 'complete_episodes')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
