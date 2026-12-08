"""LIBERO-Spatial evaluator with controllable MuJoCo agentview camera extrinsic shifts.

Supports evaluating one or multiple camera shift presets sequentially against a single
running WebSocket policy server, including sequential forgetting checks (e.g. severe -> clean).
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
import tyro

_VLA_CF_ROOT = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF")
if str(_VLA_CF_ROOT) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT))
if str(_VLA_CF_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT / "eval"))

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from libero.libero import benchmark  # noqa: E402
from openpi_client import image_tools  # noqa: E402
from openpi_client import websocket_client_policy as _websocket_client_policy  # noqa: E402
import main_cf as _orig  # noqa: E402
import cam_perturb  # noqa: E402


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8400
    resize_size: int = 256
    replan_steps: int = 10
    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 5
    starting_task_id: int = 0
    max_tasks: int = 10
    seed: int = 7
    # Comma-separated list of camera shift presets, e.g. "clean,mild,moderate,severe"
    # Or sequential forgetting test: "clean,severe,clean"
    shift_presets: str = "clean,mild,moderate,severe"
    save_sample_imgs_dir: str = ""
    out_json: str = ""
    tag: str = "diag"


def _eval_single_preset(
    args: Args,
    client: _websocket_client_policy.WebsocketClientPolicy,
    task_suite,
    preset_name: str,
    phase_idx: int,
) -> dict:
    spec = cam_perturb.PRESETS[preset_name]
    max_steps = 220 if args.task_suite_name == "libero_spatial" else 300
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    t0_preset = time.monotonic()
    infer_times_ms: list[float] = []
    per_task = []
    total_eps = 0
    total_succ = 0
    total_steps_succ = []
    # Aggregate optional telemetry returned by server
    telem_sums: dict[str, float] = {}
    telem_counts: dict[str, int] = {}
    saved_sample = False

    for task_id in range(args.starting_task_id, num_tasks):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, args.seed)

        # Capture original clean agentview camera pose once per env
        env.reset()
        cid = env.sim.model.camera_name2id("agentview")
        orig_pos = env.sim.model.cam_pos[cid].copy()
        orig_quat = env.sim.model.cam_quat[cid].copy()
        orig_look_dir = (-env.sim.data.cam_xmat[cid].reshape(3, 3)[:, 2]).copy()

        task_succ = 0
        n_trials = min(args.num_trials_per_task, len(initial_states))
        new_pos, new_quat = orig_pos, orig_quat

        for ep_idx in range(n_trials):
            env.reset()
            action_plan: collections.deque = collections.deque()
            obs = env.set_init_state(initial_states[ep_idx])
            # Apply controlled camera shift after set_init_state & forward kinematics
            new_pos, new_quat = cam_perturb.apply_camera_shift(
                env,
                spec,
                cam_name="agentview",
                orig_pos=orig_pos,
                orig_quat=orig_quat,
                orig_look_dir=orig_look_dir,
            )

            t = 0
            done = False
            infer_idx = 0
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

                if args.save_sample_imgs_dir and (not saved_sample) and task_id == args.starting_task_id and ep_idx == 0 and infer_idx == 0:
                    from PIL import Image
                    out_dir = pathlib.Path(args.save_sample_imgs_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img).save(out_dir / f"phase{phase_idx}_{preset_name}_agentview.png")
                    Image.fromarray(wrist_img).save(out_dir / f"phase{phase_idx}_{preset_name}_wrist.png")
                    saved_sample = True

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
                        ).astype(np.float32),
                        "prompt": str(task_description),
                        # Online deployment boundary signals only (NO camera extrinsics!)
                        "episode_start": bool(infer_idx == 0),
                        "step_idx": int(t - args.num_steps_wait),
                        "infer_idx": int(infer_idx),
                    }
                    t_inf = time.monotonic()
                    resp = client.infer(element)
                    infer_times_ms.append((time.monotonic() - t_inf) * 1000.0)
                    infer_idx += 1

                    telem = resp.get("telemetry")
                    if isinstance(telem, dict):
                        for k, v in telem.items():
                            if isinstance(v, (int, float)) and np.isfinite(v):
                                telem_sums[k] = telem_sums.get(k, 0.0) + float(v)
                                telem_counts[k] = telem_counts.get(k, 0) + 1

                    action_chunk = resp["actions"]
                    if action_chunk.ndim == 1:
                        action_chunk = action_chunk.reshape(1, -1)
                    action_plan.extend(action_chunk[: args.replan_steps])

                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())
                if done:
                    break
                t += 1

            total_eps += 1
            if done:
                task_succ += 1
                total_succ += 1
                total_steps_succ.append(t - args.num_steps_wait)

        try:
            env.close()
        except Exception:
            pass

        sr = task_succ / max(1, n_trials)
        per_task.append(
            {
                "task_id": task_id,
                "language": task_description,
                "trials": n_trials,
                "successes": task_succ,
                "success_rate": sr,
            }
        )
        logging.info(
            f"[{args.tag} | phase{phase_idx}:{preset_name}] Task {task_id:02d} ({task_succ}/{n_trials}={sr*100:5.1f}%) | {task_description[:50]}"
        )

    elapsed_s = time.monotonic() - t0_preset
    avg_telem = {k: telem_sums[k] / max(1, telem_counts[k]) for k in telem_sums}
    overall_sr = total_succ / max(1, total_eps)
    result = {
        "phase_idx": phase_idx,
        "preset": preset_name,
        "shift_spec": dataclasses.asdict(spec),
        "cam_pos_applied": new_pos.tolist(),
        "cam_quat_applied": new_quat.tolist(),
        "num_tasks": len(per_task),
        "num_trials_per_task": args.num_trials_per_task,
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "success_rate": overall_sr,
        "avg_succ_steps": float(np.mean(total_steps_succ)) if total_steps_succ else None,
        "avg_infer_ms": float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
        "p95_infer_ms": float(np.percentile(infer_times_ms, 95)) if infer_times_ms else 0.0,
        "elapsed_s": elapsed_s,
        "telemetry_mean": avg_telem,
        "per_task": per_task,
    }
    logging.info("=" * 76)
    logging.info(
        f"[PRESET DONE {args.tag} | phase{phase_idx}:{preset_name}] SR={overall_sr*100:.1f}% "
        f"({total_succ}/{total_eps}) | infer={result['avg_infer_ms']:.1f}ms | elapsed={elapsed_s:.1f}s | telem={avg_telem}"
    )
    logging.info("=" * 76)
    return result


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    np.random.seed(args.seed)

    presets = [p.strip() for p in args.shift_presets.split(",") if p.strip()]
    for p in presets:
        if p not in cam_perturb.PRESETS:
            raise ValueError(f"Unknown preset '{p}'. Available: {list(cam_perturb.PRESETS.keys())}")

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_meta = getattr(client, "_server_metadata", {})

    out_path = args.out_json
    if not out_path:
        out_dir = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta/results")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / f"{args.tag}.json")
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    phase_results = []
    for idx, p in enumerate(presets):
        phase_results.append(_eval_single_preset(args, client, task_suite, p, idx))
        summary = {
            "tag": args.tag,
            "suite": args.task_suite_name,
            "timestamp": datetime.now().isoformat(),
            "total_elapsed_s": time.monotonic() - t_all,
            "server_metadata": server_meta,
            "args": dataclasses.asdict(args),
            "phases": phase_results,
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
    logging.info(f"Saved full JSON summary to {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
