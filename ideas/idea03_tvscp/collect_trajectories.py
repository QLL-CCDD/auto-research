"""Trajectory & multi-signal collector for Idea 3 (Conformal-Recovery) on LIBERO suites.

Runs exact vanilla SmolVLA rollouts (FP32, 256x256, 180-deg flip, replan_steps=10) while logging:
- Per-decision-step Flow-Matching uncertainty signals (curv, ode_vel_accel, vel1 dispersion, optional full-ODE dispersion)
- Inter-chunk temporal disagreement
- Proprioceptive kinematics & stagnation metrics (net displacement, path length, tortuosity, gripper toggles)
- Compact VLM visual prefix embeddings (saved to .npz for zero-leakage offline OOD/conformal benchmarking)
- Precise latency decomposition (VLM prefill vs main denoise vs 1-step probe vs full-ODE probe)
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
from typing import Any

import numpy as np
import torch
import tyro

# Ensure shared VLA-CF libero package is importable
_VLA_CF_ROOT = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF")
if str(_VLA_CF_ROOT) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT))

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

from smolvla_probe import SmolVLAProbeEngine, quat2axisangle  # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
MAX_STEPS_MAP = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclasses.dataclass
class Args:
    suite: str = "libero_10"
    num_trials: int = 10
    starting_task_id: int = 0
    max_tasks: int = 10
    replan_steps: int = 10
    env_resolution: int = 256
    num_steps_wait: int = 10
    seed: int = 7
    n_probe: int = 5
    compute_ode_probe: bool = True
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    out_dir: str = "/root/autodl-tmp/vla_shared/exp_d3_conformal/data"
    tag: str = ""


def _make_env(task, resolution: int, seed: int):
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task.language


def _compute_kinematic_signals(
    pos_hist: list[np.ndarray],
    grip_hist: list[np.ndarray],
    vis_hist: list[np.ndarray],
    win_short: int = 3,
    win_long: int = 5,
) -> dict[str, float]:
    """Compute progress, stagnation, oscillation & visual-change kinematics."""
    out: dict[str, float] = {}
    n = len(pos_hist)
    for w, name in [(win_short, "w3"), (win_long, "w5")]:
        if n >= w + 1:
            pts = np.stack(pos_hist[-(w + 1) :], axis=0)  # (w+1, 3)
            steps = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
            path_len = float(np.sum(steps))
            net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
            # Stagnation: high when EEF barely progresses net distance
            out[f"net_disp_{name}"] = net_disp
            out[f"path_len_{name}"] = path_len
            out[f"tortuosity_{name}"] = float(path_len / (net_disp + 1e-3))
            # Visual temporal delta (cosine distance between current and w steps ago)
            v_now = vis_hist[-1]
            v_old = vis_hist[-(w + 1)]
            cos_sim = float(np.dot(v_now, v_old) / (np.linalg.norm(v_now) * np.linalg.norm(v_old) + 1e-8))
            out[f"vis_delta_{name}"] = 1.0 - cos_sim
            # Gripper range over window
            g = np.stack(grip_hist[-(w + 1) :], axis=0)
            g_span = float(np.max(g[:, 0]) - np.min(g[:, 0]))
            out[f"grip_span_{name}"] = g_span
        else:
            out[f"net_disp_{name}"] = 0.1
            out[f"path_len_{name}"] = 0.1
            out[f"tortuosity_{name}"] = 1.0
            out[f"vis_delta_{name}"] = 0.05
            out[f"grip_span_{name}"] = 0.0
    if n >= 2:
        out["step_disp"] = float(np.linalg.norm(pos_hist[-1] - pos_hist[-2]))
        v_now, v_prev = vis_hist[-1], vis_hist[-2]
        out["vis_delta_1"] = 1.0 - float(
            np.dot(v_now, v_prev) / (np.linalg.norm(v_now) * np.linalg.norm(v_prev) + 1e-8)
        )
    else:
        out["step_disp"] = 0.0
        out["vis_delta_1"] = 0.0
    return out


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.suite}_t{args.num_trials}_r{args.replan_steps}_s{args.seed}"

    logging.info(f"Loading SmolVLAProbeEngine from {args.model_path} ...")
    engine = SmolVLAProbeEngine(model_path=args.model_path, device="cuda")

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.suite]()
    max_steps = MAX_STEPS_MAP[args.suite]
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    episodes_meta: list[dict[str, Any]] = []
    per_task_summary: list[dict[str, Any]] = []
    all_vis_feats: list[np.ndarray] = []
    all_eef_pos: list[np.ndarray] = []
    all_ep_ids: list[int] = []
    all_step_idx: list[int] = []
    all_t_env: list[int] = []

    timing_acc: dict[str, list[float]] = collections.defaultdict(list)
    t_start_all = time.monotonic()
    total_eps = 0
    total_succ = 0

    for task_id in range(args.starting_task_id, num_tasks):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _make_env(task, args.env_resolution, args.seed)
        n_trials = min(args.num_trials, len(initial_states))
        task_succ = 0

        for ep_idx in range(n_trials):
            ep_global_id = len(episodes_meta)
            # Deterministic per-(task_id, ep_idx) RNGs for exact Paired CRN reproducibility!
            ep_seed = args.seed * 10000 + task_id * 100 + ep_idx
            ep_rng = torch.Generator(device=engine.device)
            ep_rng.manual_seed(ep_seed)
            probe_rng = torch.Generator(device=engine.device)
            probe_rng.manual_seed(ep_seed + 777777)

            env.reset()
            obs = env.set_init_state(initial_states[ep_idx])
            action_plan: collections.deque = collections.deque()
            prev_chunk: np.ndarray | None = None

            pos_hist: list[np.ndarray] = []
            grip_hist: list[np.ndarray] = []
            vis_hist: list[np.ndarray] = []
            step_records: list[dict[str, Any]] = []

            t = 0
            done = False
            decision_k = 0
            while t < max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                if not action_plan:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                    eef_aa = quat2axisangle(obs["robot0_eef_quat"])
                    grip_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                    state_8 = np.concatenate([eef_pos, eef_aa, grip_qpos], axis=0).astype(np.float32)

                    res = engine.infer_with_signals(
                        img_hwc=img,
                        wrist_hwc=wrist,
                        state_8=state_8,
                        prompt=str(task_description),
                        episode_rng=ep_rng,
                        probe_rng=probe_rng,
                        prev_chunk=prev_chunk,
                        replan_steps=args.replan_steps,
                        n_probe=args.n_probe,
                        compute_vel1_probe=True,
                        compute_ode_probe=args.compute_ode_probe,
                        keep_kv=False,
                    )
                    for k_t, v_t in res.timings_ms.items():
                        timing_acc[k_t].append(v_t)

                    pos_hist.append(eef_pos.copy())
                    grip_hist.append(grip_qpos.copy())
                    vis_hist.append(res.vis_feat.copy())
                    kin = _compute_kinematic_signals(pos_hist, grip_hist, vis_hist)

                    t_eff = t - args.num_steps_wait
                    rec = {
                        "k": decision_k,
                        "t_env": t_eff,
                        "phase": float(t_eff) / float(max_steps),
                        "eef_pos": [float(x) for x in eef_pos],
                        "grip_qpos": [float(x) for x in grip_qpos],
                        **res.signals,
                        **kin,
                    }
                    step_records.append(rec)

                    all_vis_feats.append(res.vis_feat.astype(np.float16))
                    all_eef_pos.append(eef_pos.astype(np.float32))
                    all_ep_ids.append(ep_global_id)
                    all_step_idx.append(decision_k)
                    all_t_env.append(t_eff)

                    prev_chunk = res.actions.copy()
                    action_plan.extend(res.actions[: args.replan_steps])
                    decision_k += 1

                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())
                if done or env.check_success():
                    done = True
                    break
                t += 1

            is_succ = bool(done)
            total_eps += 1
            if is_succ:
                task_succ += 1
                total_succ += 1

            episodes_meta.append(
                {
                    "ep_id": ep_global_id,
                    "task_id": task_id,
                    "ep_idx": ep_idx,
                    "ep_seed": ep_seed,
                    "language": str(task_description),
                    "bddl": f"{task.problem_folder}/{task.bddl_file}",
                    "success": is_succ,
                    "final_t": int(t - args.num_steps_wait),
                    "max_steps": max_steps,
                    "n_decisions": len(step_records),
                    "steps": step_records,
                }
            )

        try:
            env.close()
        except Exception:
            pass

        sr = task_succ / max(1, n_trials)
        per_task_summary.append(
            {
                "task_id": task_id,
                "language": str(task_description),
                "trials": n_trials,
                "successes": task_succ,
                "success_rate": sr,
            }
        )
        logging.info(
            f"[Task {task_id:02d}] {task_description[:52]:52s} | SR={sr*100:5.1f}% ({task_succ}/{n_trials}) | "
            f"cum={total_succ}/{total_eps} ({total_succ/max(1,total_eps)*100:5.1f}%)"
        )

    elapsed_s = time.monotonic() - t_start_all
    timings_summary = {k: float(np.mean(v)) for k, v in timing_acc.items() if v}

    out_json = out_dir / f"{tag}.json"
    out_npz = out_dir / f"{tag}_feats.npz"
    payload = {
        "tag": tag,
        "suite": args.suite,
        "args": dataclasses.asdict(args),
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "overall_success_rate": total_succ / max(1, total_eps),
        "elapsed_s": elapsed_s,
        "timings_ms_mean": timings_summary,
        "per_task": per_task_summary,
        "episodes": episodes_meta,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f)

    np.savez_compressed(
        out_npz,
        vis_feats=np.stack(all_vis_feats, axis=0) if all_vis_feats else np.zeros((0, 1), dtype=np.float16),
        eef_pos=np.stack(all_eef_pos, axis=0) if all_eef_pos else np.zeros((0, 3), dtype=np.float32),
        ep_ids=np.asarray(all_ep_ids, dtype=np.int32),
        step_idx=np.asarray(all_step_idx, dtype=np.int32),
        t_env=np.asarray(all_t_env, dtype=np.int32),
    )

    logging.info("=" * 72)
    logging.info(
        f"[DONE {tag}] SR={total_succ}/{total_eps} ({total_succ/max(1,total_eps)*100:.1f}%) | "
        f"elapsed={elapsed_s:.1f}s | timings_ms={ {k: round(v,2) for k,v in timings_summary.items()} }"
    )
    logging.info(f"Saved -> {out_json} & {out_npz}")
    logging.info("=" * 72)


if __name__ == "__main__":
    main(tyro.cli(Args))
