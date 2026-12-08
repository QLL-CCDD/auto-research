"""Fast, video-optional LIBERO-CF / standard LIBERO evaluator.

Bit-compatible with VLA-CF/eval/main_cf.py physics, image preprocessing (180-deg flip + resize_with_pad),
initial states, action chunk execution, touch detection, and custom OR-condition evaluation,
while skipping expensive per-episode mp4/PLY disk I/O by default and outputting clean JSON metrics.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import pathlib
import sys
import time
from datetime import datetime

import numpy as np
import tqdm
import tyro

# Ensure VLA-CF eval helpers and libero are importable
_VLA_CF_ROOT = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF")
if str(_VLA_CF_ROOT) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT))
if str(_VLA_CF_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT / "eval"))

from libero.libero import benchmark  # noqa: E402
from openpi_client import image_tools  # noqa: E402
from openpi_client import websocket_client_policy as _websocket_client_policy  # noqa: E402

import main_cf as _orig  # noqa: E402


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    task_suite_name: str = "libero_cf_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 10
    starting_task_id: int = 0
    max_tasks: int = 100
    seed: int = 7
    use_custom_conditions: bool = True
    save_videos: bool = False
    out_json: str = ""
    tag: str = ""


def _infer_faithful_and_biased(suite_name: str, task_description: str, selected_conditions: list[str]) -> tuple[str | None, str | None]:
    """Identify (faithful_cond, biased_cond) for LIBERO-CF suites."""
    if not selected_conditions:
        return None, None
    lang = task_description.lower()
    if suite_name.startswith("libero_cf_spatial"):
        biased = "on akita_black_bowl_1 plate_1" if "on akita_black_bowl_1 plate_1" in selected_conditions else None
        if "black bowl" in lang:
            faithful = "on akita_black_bowl_2 plate_1"
        elif "cookie box" in lang:
            faithful = "on cookies_1 plate_1"
        elif "ramekin" in lang:
            faithful = "on glazed_rim_porcelain_ramekin_1 plate_1"
        else:
            faithful = selected_conditions[0]
        if faithful not in selected_conditions:
            faithful = selected_conditions[0]
        return faithful, biased
    # Generic fallback for other suites: first condition is faithful, second is biased if present
    faithful = selected_conditions[0]
    biased = selected_conditions[1] if len(selected_conditions) > 1 else None
    return faithful, biased


def run_eval(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    is_cf = args.task_suite_name.startswith("libero_cf")
    conditions_db = _orig._load_custom_conditions_db(args.task_suite_name) if (args.use_custom_conditions and is_cf) else None

    max_steps_map = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
        "libero_cf_spatial": 220,
        "libero_cf_spatial_focused": 220,
        "libero_cf_ood": 220,
        "libero_cf_object": 280,
        "libero_cf_long": 500,
    }
    max_steps = max_steps_map[args.task_suite_name]

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_meta = getattr(client, "_server_metadata", {})

    t_start_all = time.monotonic()
    infer_times_ms: list[float] = []
    per_task_results = []

    total_eps = 0
    total_std_succ = 0
    total_f_touch = 0
    total_f_succ = 0
    total_b_touch = 0
    total_b_succ = 0
    total_cf_eps = 0

    for task_id in range(args.starting_task_id, num_tasks):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, args.seed)

        task_bddl_file = task.problem_folder + "/" + task.bddl_file
        selected_conditions: list[str] = []
        subject_to_body_cache: dict[str, str | None] = {}
        if conditions_db is not None:
            selected_conditions = _orig._get_conditions_for_task(conditions_db, task_bddl_file)
            if selected_conditions:
                try:
                    env.set_custom_conditions(selected_conditions)
                    env.set_success_any_conditions(selected_conditions)
                except Exception:
                    pass
                for cond in selected_conditions:
                    subj = _orig._condition_subject_token(cond)
                    if subj and subj not in subject_to_body_cache:
                        subject_to_body_cache[subj] = _orig._resolve_instance_root_body_name(env, subj)

        cond_stats = {c: {"episodes": 0, "touches": 0, "successes": 0} for c in selected_conditions}
        task_std_succ = 0
        n_trials = min(args.num_trials_per_task, len(initial_states))

        for ep_idx in range(n_trials):
            env.reset()
            action_plan: collections.deque = collections.deque()
            obs = env.set_init_state(initial_states[ep_idx])
            per_cond_touched = {c: False for c in selected_conditions}

            t = 0
            done = False
            while t < max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(_orig.LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                )
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )

                if not action_plan:
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _orig._quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": str(task_description),
                    }
                    t_inf = time.monotonic()
                    resp = client.infer(element)
                    infer_times_ms.append((time.monotonic() - t_inf) * 1000.0)
                    action_chunk = resp["actions"]
                    if action_chunk.ndim == 1:
                        action_chunk = action_chunk.reshape(1, -1)
                    action_plan.extend(action_chunk[: args.replan_steps])

                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())

                if selected_conditions:
                    contact_names = _orig._get_gripper_contact_body_names(env)
                    for cond in selected_conditions:
                        if per_cond_touched[cond]:
                            continue
                        subj = _orig._condition_subject_token(cond)
                        resolved = subject_to_body_cache.get(subj) if subj else None
                        if resolved and (resolved in contact_names):
                            per_cond_touched[cond] = True

                if done:
                    break
                t += 1

            total_eps += 1
            if done:
                task_std_succ += 1
                total_std_succ += 1

            if selected_conditions:
                try:
                    cond_results = env.evaluate_conditions(selected_conditions)
                except Exception:
                    cond_results = {}
                for cond in selected_conditions:
                    cond_stats[cond]["episodes"] += 1
                    if per_cond_touched[cond]:
                        cond_stats[cond]["touches"] += 1
                    if bool(cond_results.get(cond, False)):
                        cond_stats[cond]["successes"] += 1

        try:
            env.close()
        except Exception:
            pass

        f_cond, b_cond = _infer_faithful_and_biased(args.task_suite_name, task_description, selected_conditions)
        entry: dict = {
            "task_id": task_id,
            "bddl": task_bddl_file,
            "language": task_description,
            "trials": n_trials,
            "std_success_rate": task_std_succ / max(1, n_trials),
            "faithful_cond": f_cond,
            "biased_cond": b_cond,
            "cond_stats": cond_stats,
        }
        if f_cond and f_cond in cond_stats:
            ft = cond_stats[f_cond]["touches"]
            fs = cond_stats[f_cond]["successes"]
            entry["faithful_touch_rate"] = ft / max(1, n_trials)
            entry["faithful_success_rate"] = fs / max(1, n_trials)
            total_f_touch += ft
            total_f_succ += fs
            total_cf_eps += n_trials
        if b_cond and b_cond in cond_stats:
            bt = cond_stats[b_cond]["touches"]
            bs = cond_stats[b_cond]["successes"]
            entry["biased_touch_rate"] = bt / max(1, n_trials)
            entry["biased_success_rate"] = bs / max(1, n_trials)
            total_b_touch += bt
            total_b_succ += bs

        per_task_results.append(entry)
        if is_cf and f_cond:
            logging.info(
                f"[Task {task_id:02d}] {task_description[:48]:48s} | "
                f"F.Touch={entry.get('faithful_touch_rate',0)*100:5.1f}% F.Succ={entry.get('faithful_success_rate',0)*100:5.1f}% | "
                f"B.Touch={entry.get('biased_touch_rate',0)*100:5.1f}% B.Succ={entry.get('biased_success_rate',0)*100:5.1f}%"
            )
        else:
            logging.info(
                f"[Task {task_id:02d}] {task_description[:48]:48s} | Std.Succ={entry['std_success_rate']*100:5.1f}%"
            )

    elapsed_s = time.monotonic() - t_start_all
    summary = {
        "tag": args.tag,
        "suite": args.task_suite_name,
        "num_tasks": len(per_task_results),
        "num_trials_per_task": args.num_trials_per_task,
        "total_episodes": total_eps,
        "elapsed_s": elapsed_s,
        "avg_client_infer_ms": float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
        "p95_client_infer_ms": float(np.percentile(infer_times_ms, 95)) if infer_times_ms else 0.0,
        "std_success_rate": total_std_succ / max(1, total_eps),
        "faithful_touch_rate": total_f_touch / max(1, total_cf_eps) if total_cf_eps else None,
        "faithful_success_rate": total_f_succ / max(1, total_cf_eps) if total_cf_eps else None,
        "biased_touch_rate": total_b_touch / max(1, total_cf_eps) if total_cf_eps else None,
        "biased_success_rate": total_b_succ / max(1, total_cf_eps) if total_cf_eps else None,
        "server_metadata": server_meta,
        "args": dataclasses.asdict(args),
        "per_task": per_task_results,
    }

    logging.info("=" * 72)
    if total_cf_eps:
        logging.info(
            f"[SUMMARY {args.tag}] suite={args.task_suite_name} eps={total_cf_eps} | "
            f"F.Touch={summary['faithful_touch_rate']*100:.1f}% F.Succ={summary['faithful_success_rate']*100:.1f}% | "
            f"B.Touch={summary['biased_touch_rate']*100:.1f}% B.Succ={summary['biased_success_rate']*100:.1f}% | "
            f"infer={summary['avg_client_infer_ms']:.1f}ms elapsed={elapsed_s:.1f}s"
        )
    else:
        logging.info(
            f"[SUMMARY {args.tag}] suite={args.task_suite_name} eps={total_eps} | "
            f"Std.Succ={summary['std_success_rate']*100:.1f}% | "
            f"infer={summary['avg_client_infer_ms']:.1f}ms elapsed={elapsed_s:.1f}s"
        )
    logging.info("=" * 72)

    out_path = args.out_json
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = pathlib.Path("/root/autodl-tmp/vla_shared/runs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / f"{args.tag or args.task_suite_name}_{ts}.json")
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"Saved JSON summary to {out_path}")


if __name__ == "__main__":
    run_eval(tyro.cli(Args))
