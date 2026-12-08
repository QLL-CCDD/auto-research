"""Zero-Forgetting Viewpoint TTA Evaluator on SmolVLA (0.45B) — Strict FP32 & Bit-Exact Paired CRN.

Single-process resident SmolVLA evaluator supporting multi-mode batch runs (--modes vanilla,asift_v1)
across arbitrary LIBERO suites (libero_spatial / libero_object / libero_goal / libero_10) with:
  - Official SmolVLA-LIBERO alignment (256x256 180-deg flip, replan_steps=10, 8D state, strict FP32)
  - Per-episode isolated RNG seeding (seed*10000 + task_id*100 + ep_idx) for exact Paired CRN
    and exact bit-identical clean-vs-clean_return zero-forgetting verification
  - Strict Leave-One-Task-Out (LOTO) 1-shot sparse RootSIFT anchor (auto-captured per suite)
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import pathlib
import sys
import tempfile
import time
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import torch
import tyro

_SHARED = pathlib.Path("/root/autodl-tmp/vla_shared")
if str(_SHARED / "VLA-CF") not in sys.path:
    sys.path.insert(0, str(_SHARED / "VLA-CF"))
if str(_SHARED / "VLA-CF/eval") not in sys.path:
    sys.path.insert(0, str(_SHARED / "VLA-CF/eval"))

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from libero.libero import benchmark  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402
from openpi_client import image_tools  # noqa: E402
import main_cf as _orig  # noqa: E402
import cam_perturb  # noqa: E402
from asift_rectifier import ASIFTProjectiveRectifier  # noqa: E402


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    task_suite_name: str = "libero_object"
    num_trials_per_task: int = 3
    starting_task_id: int = 0
    max_tasks: int = 10
    replan_steps: int = 10
    num_steps_wait: int = 10
    resize_size: int = 256
    seed: int = 7
    shift_presets: str = "clean,mild,moderate,severe,severe_neg,clean"
    modes: str = "vanilla,asift_v1"
    asift_ref_primary: str = ""
    asift_ref_alt: str = ""
    asift_ood_disp_px: float = 5.5
    asift_y_min_px: int = 45
    out_dir: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/results"
    tag_prefix: str = "d4_smolvla_crn"
    device: str = "cuda"


class SmolVLAResidentEngine:
    """Strictly FP32 SmolVLA-LIBERO inference engine with per-episode isolated RNG."""

    def __init__(self, args: Args) -> None:
        self.args = args
        self.device = torch.device(args.device)
        t0 = time.monotonic()

        self.policy = SmolVLAPolicy.from_pretrained(args.model_path).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        for p in self.policy.parameters():
            p.requires_grad_(False)

        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.rng = torch.Generator(device=self.device)
        logging.info(
            f"Loaded SmolVLA (FP32) from {args.model_path} in {time.monotonic() - t0:.2f}s "
            f"(chunk={self.chunk_size}, act_dim={self.action_dim})"
        )

    def reset_seed(self, seed: int) -> None:
        self.rng.manual_seed(int(seed))

    @torch.no_grad()
    def infer_actions(self, img_ext_rgb: np.ndarray, img_wrist_rgb: np.ndarray, state_8d: np.ndarray, prompt: str) -> tuple[np.ndarray, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        raw = {
            "observation.images.image": torch.from_numpy(np.ascontiguousarray(img_ext_rgb)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.images.image2": torch.from_numpy(np.ascontiguousarray(img_wrist_rgb)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(np.ascontiguousarray(state_8d)).contiguous().float(),
            "task": str(prompt),
        }
        batch = self.preprocess(raw)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        noise = torch.randn(
            (1, self.chunk_size, self.max_action_dim),
            generator=self.rng,
            device=self.device,
            dtype=torch.float32,
        )
        actions = self.policy.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
        actions_7 = actions[:, :, : self.action_dim]
        actions_unnorm = self.postprocess(actions_7.squeeze(0))
        actions_np = actions_unnorm.detach().cpu().numpy().astype(np.float32)

        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return actions_np, infer_ms


def _capture_loto_anchors(task_suite, args: Args, tmp_dir: pathlib.Path) -> tuple[str, str]:
    """Capture 1-shot clean LOTO anchor frames (primary=last task, alt=first task) for any suite."""
    prim_tid = task_suite.n_tasks - 1
    alt_tid = 0
    paths: list[str] = []
    for tid in [prim_tid, alt_tid]:
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        env, _ = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, args.seed)
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        out_p = tmp_dir / f"{args.task_suite_name}_anchor_task{tid:02d}.png"
        cv2.imwrite(str(out_p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        paths.append(str(out_p))
        env.close()
    logging.info(f"Captured LOTO anchors for {args.task_suite_name}: primary=task{prim_tid}, alt=task{alt_tid}")
    return paths[0], paths[1]


def _eval_single_mode(
    args: Args,
    engine: SmolVLAResidentEngine,
    task_suite,
    mode: str,
    ref_primary: str,
    ref_alt: str,
    prim_tid: int,
) -> dict[str, Any]:
    presets = [p.strip() for p in args.shift_presets.split(",") if p.strip()]
    max_steps = 220 if args.task_suite_name == "libero_spatial" else (280 if args.task_suite_name in ("libero_object", "libero_goal") else 520)
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    rectifier = None
    if mode == "asift_v1":
        rectifier = ASIFTProjectiveRectifier(
            ref_primary_img_path=ref_primary,
            ref_alt_img_path=ref_alt,
            ood_disp_thresh=args.asift_ood_disp_px,
            y_min_px=args.asift_y_min_px,
            use_warm_reuse=True,
        )
    elif mode != "vanilla":
        raise ValueError(f"Unsupported mode: {mode}")

    out_path = pathlib.Path(args.out_dir) / f"{args.tag_prefix}_{args.task_suite_name}_{mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "tag": f"{args.tag_prefix}_{args.task_suite_name}_{mode}",
        "model": "smolvla_libero",
        "mode": mode,
        "suite": args.task_suite_name,
        "timestamp": datetime.now().isoformat(),
        "args": dataclasses.asdict(args),
        "phases": [],
    }

    for phase_idx, preset_name in enumerate(presets):
        spec = cam_perturb.PRESETS[preset_name]
        t0_phase = time.monotonic()
        infer_times_ms: list[float] = []
        rect_times_ms: list[float] = []
        per_task = []
        ep_records = []
        total_eps = 0
        total_succ = 0
        telem_sums: dict[str, float] = {}
        telem_counts: dict[str, int] = {}

        for task_id in range(args.starting_task_id, num_tasks):
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            env, task_description = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, args.seed)

            env.reset()
            cid = env.sim.model.camera_name2id("agentview")
            orig_pos = env.sim.model.cam_pos[cid].copy()
            orig_quat = env.sim.model.cam_quat[cid].copy()
            orig_look_dir = (-env.sim.data.cam_xmat[cid].reshape(3, 3)[:, 2]).copy()

            task_succ = 0
            n_trials = min(args.num_trials_per_task, len(initial_states))

            for ep_idx in range(n_trials):
                ep_seed = int(args.seed) * 10000 + int(task_id) * 100 + int(ep_idx)
                env.seed(ep_seed)
                env.reset()
                engine.reset_seed(ep_seed)
                action_plan: collections.deque = collections.deque()
                obs = env.set_init_state(initial_states[ep_idx])
                cam_perturb.apply_camera_shift(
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
                ep_is_shifted = 0.0
                while t < max_steps + args.num_steps_wait:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    if not action_plan:
                        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size))

                        if rectifier is not None:
                            t_r = time.perf_counter()
                            if infer_idx == 0:
                                loto_prompt = "on the wooden cabinet" if task_id == prim_tid else str(task_description)
                                is_shifted, r_telem = rectifier.estimate_on_episode_start(img, loto_prompt)
                                ep_is_shifted = 1.0 if is_shifted else 0.0
                                for k, v in r_telem.items():
                                    if isinstance(v, (int, float)):
                                        telem_sums[k] = telem_sums.get(k, 0.0) + float(v)
                                        telem_counts[k] = telem_counts.get(k, 0) + 1
                                telem_sums["is_shifted"] = telem_sums.get("is_shifted", 0.0) + ep_is_shifted
                                telem_counts["is_shifted"] = telem_counts.get("is_shifted", 0) + 1
                            if ep_is_shifted > 0.5:
                                img = rectifier.warp(img)
                            rect_times_ms.append((time.perf_counter() - t_r) * 1000.0)

                        state_8d = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _orig._quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ).astype(np.float32)

                        chunk, inf_ms = engine.infer_actions(img, wrist_img, state_8d, str(task_description))
                        infer_times_ms.append(inf_ms)
                        action_plan.extend(chunk[: args.replan_steps])
                        infer_idx += 1

                    action = action_plan.popleft()
                    obs, _, done, _ = env.step(action.tolist())
                    if done:
                        task_succ += 1
                        total_succ += 1
                        break
                    t += 1

                total_eps += 1
                ep_records.append(
                    {
                        "task_id": task_id,
                        "ep_idx": ep_idx,
                        "success": bool(done),
                        "steps": int(max(0, t - args.num_steps_wait)),
                        "is_shifted": float(ep_is_shifted),
                    }
                )

            env.close()
            per_task.append(
                {
                    "task_id": task_id,
                    "description": task_description,
                    "successes": task_succ,
                    "episodes": n_trials,
                    "success_rate": task_succ / max(1, n_trials),
                }
            )
            logging.info(
                f"[{mode} | {args.task_suite_name} | phase{phase_idx}:{preset_name}] Task {task_id:02d} ({task_succ}/{n_trials}={task_succ/max(1,n_trials)*100:5.1f}%) | {task_description[:55]}"
            )

        sr = total_succ / max(1, total_eps)
        telem_mean = {k: telem_sums[k] / max(1, telem_counts[k]) for k in telem_sums}
        phase_res = {
            "phase_idx": phase_idx,
            "preset": preset_name,
            "spec": dataclasses.asdict(spec),
            "episodes": total_eps,
            "successes": total_succ,
            "success_rate": sr,
            "mean_infer_ms": float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
            "mean_rect_ms": float(np.mean(rect_times_ms)) if rect_times_ms else 0.0,
            "elapsed_sec": time.monotonic() - t0_phase,
            "telemetry_mean": telem_mean,
            "per_task": per_task,
            "episode_records": ep_records,
        }
        summary["phases"].append(phase_res)
        logging.info("=" * 80)
        logging.info(
            f"[PHASE DONE {mode} | {args.task_suite_name} | phase{phase_idx}:{preset_name}] SR={sr*100:.1f}% ({total_succ}/{total_eps}) "
            f"| infer={phase_res['mean_infer_ms']:.1f}ms | rect={phase_res['mean_rect_ms']:.2f}ms "
            f"| elapsed={phase_res['elapsed_sec']:.1f}s | telem={ {k: round(v, 3) for k, v in telem_mean.items()} }"
        )
        logging.info("=" * 80)
        out_path.write_text(json.dumps(summary, indent=2))

    logging.info(f"Saved complete SmolVLA CRN ViewTTA results to {out_path}")
    return summary


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    prim_tid = task_suite.n_tasks - 1

    with tempfile.TemporaryDirectory(prefix="d4_smolvla_loto_") as tmp_s:
        if args.asift_ref_primary and pathlib.Path(args.asift_ref_primary).exists():
            ref_primary = args.asift_ref_primary
            ref_alt = args.asift_ref_alt if (args.asift_ref_alt and pathlib.Path(args.asift_ref_alt).exists()) else ""
        else:
            ref_primary, ref_alt = _capture_loto_anchors(task_suite, args, pathlib.Path(tmp_s))

        engine = SmolVLAResidentEngine(args)
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            logging.info(f"\n>>> Starting SmolVLA CRN ViewTTA mode={mode} suite={args.task_suite_name} <<<")
            _eval_single_mode(args, engine, task_suite, mode, ref_primary, ref_alt, prim_tid)


if __name__ == "__main__":
    main(tyro.cli(Args))
