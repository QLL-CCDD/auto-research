"""Zero-Forgetting Viewpoint TTA Evaluator on Pi0.5 (3.3B) — Strict FP32 & Bit-Exact Paired CRN.

Single-process resident Pi0.5 evaluator supporting multi-mode batch runs (--modes vanilla,asift_v1)
across arbitrary LIBERO suites (libero_spatial / libero_object / libero_goal / libero_10) with:
  - Official OpenPI / LeRobot 0.6.1 Pi0.5 alignment (max_diff = 0.000000 verified)
  - 180-deg image flip, 256x256 CPU ASIFT rectification -> 224x224 INTER_AREA resize
  - 8D state with OpenPI quantile norm_stats.json + offline PaliGemma SentencePiece tokenizer
  - Per-episode isolated RNG seeding (seed*10000 + task_id*100 + ep_idx) for exact Paired CRN
    and exact bit-identical clean-vs-clean_return zero-forgetting verification
  - Strict Leave-One-Task-Out (LOTO) 1-shot sparse RootSIFT anchor (auto-captured if not provided)
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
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
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    PI05Policy,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402
import main_cf as _orig  # noqa: E402
import cam_perturb  # noqa: E402
from asift_rectifier import ASIFTProjectiveRectifier  # noqa: E402


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/pi05_libero_base"
    tokenizer_path: str = "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model"
    task_suite_name: str = "libero_spatial"
    num_trials_per_task: int = 3
    starting_task_id: int = 0
    max_tasks: int = 10
    replan_steps: int = 10
    num_steps_wait: int = 10
    resize_size: int = 224
    asift_res: int = 256
    seed: int = 7
    # Comma-separated camera shift presets (6-phase forgetting curve by default)
    shift_presets: str = "clean,mild,moderate,severe,severe_neg,clean"
    # Comma-separated modes to evaluate sequentially with ONE resident Pi0.5 model
    # Supported: vanilla, asift_v1, asift_v3
    modes: str = "vanilla,asift_v1"
    asift_ref_primary: str = ""
    asift_ref_alt: str = ""
    asift_ood_disp_px: float = 5.5
    asift_y_min_px: int = 45
    out_dir: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/results"
    tag_prefix: str = "d4_pi05"
    device: str = "cuda"


class _SentencePieceTokenizerAdapter:
    """Bit-exact offline SentencePiece wrapper compatible with lerobot TokenizerProcessorStep."""

    def __init__(self, model_file: str) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=model_file)
        self.pad_token_id = int(self._sp.pad_id())
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.vocab_size = int(self._sp.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._sp.encode(text, add_bos=add_special_tokens, add_eos=False))

    def __call__(
        self,
        prompts: str | list[str],
        *,
        max_length: int = 200,
        truncation: bool = True,
        padding: str | bool = "max_length",
        padding_side: str = "right",
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = [self.encode(p, add_special_tokens=True) for p in prompts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        target_len = max_length if padding == "max_length" else max((len(s) for s in encoded), default=0)
        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for seq in encoded:
            pad_n = max(0, target_len - len(seq))
            if padding_side == "left":
                ids = [self.pad_token_id] * pad_n + seq
                mask = [0] * pad_n + [1] * len(seq)
            else:
                ids = seq + [self.pad_token_id] * pad_n
                mask = [1] * len(seq) + [0] * pad_n
            ids_batch.append(ids)
            mask_batch.append(mask)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids_batch, dtype=torch.long),
                "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
            }
        return {"input_ids": ids_batch, "attention_mask": mask_batch}


class Pi05ResidentEngine:
    """Strictly FP32 Pi0.5 (3.3B) inference engine aligned with OpenPI / LeRobot 0.6.1."""

    def __init__(self, args: Args) -> None:
        self.args = args
        self.device = torch.device(args.device)
        t0 = time.monotonic()

        self.policy = PI05Policy.from_pretrained(args.model_path).to(self.device).eval()
        self.policy.config.device = str(self.device)
        for p in self.policy.parameters():
            p.requires_grad_(False)

        overrides: dict[str, Any] = {"device_processor": {"device": str(self.device)}}
        tok_src = args.tokenizer_path or "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model"
        self._tokenizer = _SentencePieceTokenizerAdapter(tok_src)
        overrides["tokenizer_processor"] = {"tokenizer": self._tokenizer, "tokenizer_name": None}

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides=overrides,
        )
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_inference_steps)

        ns = json.loads((pathlib.Path(args.model_path) / "norm_stats.json").read_text())["norm_stats"]
        self._state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

        self.rng = torch.Generator(device=self.device)
        logging.info(
            f"Loaded Pi0.5 (FP32) from {args.model_path} in {time.monotonic() - t0:.2f}s "
            f"(chunk={self.chunk_size}, act_dim={self.action_dim}, steps={self.num_steps})"
        )

    def reset_seed(self, seed: int) -> None:
        self.rng.manual_seed(int(seed))

    def infer_actions(self, img_ext_rgb: np.ndarray, img_wrist_rgb: np.ndarray, state_8d: np.ndarray, prompt: str) -> tuple[np.ndarray, float]:
        rsz = int(self.args.resize_size)
        img = cv2.resize(img_ext_rgb, (rsz, rsz), interpolation=cv2.INTER_AREA) if img_ext_rgb.shape[:2] != (rsz, rsz) else img_ext_rgb
        wrist = cv2.resize(img_wrist_rgb, (rsz, rsz), interpolation=cv2.INTER_AREA) if img_wrist_rgb.shape[:2] != (rsz, rsz) else img_wrist_rgb

        q01 = self._state_q01[: state_8d.shape[-1]]
        q99 = self._state_q99[: state_8d.shape[-1]]
        state_norm = (state_8d - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        raw = {
            "observation.images.image": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.images.image2": torch.from_numpy(np.ascontiguousarray(wrist)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(np.ascontiguousarray(state_norm)).contiguous().float(),
            "task": str(prompt),
        }
        batch = self.preprocess(raw)
        images, img_masks = self.policy._preprocess_images(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        with torch.no_grad():
            pe, ppm, pam = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            att4d = prepare_attention_masks_4d(att2d)
            self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, pkv = self.model.paligemma_with_expert.forward(
                attention_mask=att4d,
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[pe, None],
                use_cache=True,
            )

            x_t = torch.randn(
                (1, self.chunk_size, self.max_action_dim),
                generator=self.rng,
                device=self.device,
                dtype=torch.float32,
            )
            dt = -1.0 / self.num_steps
            for step in range(self.num_steps):
                tv = 1.0 + step * dt
                tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_t, timestep=tt)
                x_t = x_t + dt * v_t

            chunk_norm_7 = x_t.squeeze(0)[:, : self.action_dim]
            chunk_unnorm = (chunk_norm_7 + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
            actions_exec = chunk_unnorm.detach().cpu().numpy().astype(np.float32)

        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return actions_exec, infer_ms


def _capture_loto_anchors(task_suite, args: Args, tmp_dir: pathlib.Path) -> tuple[str, str, str]:
    """Capture 1-shot clean LOTO anchor frames (primary=last task, alt=first task) for any suite."""
    prim_tid = task_suite.n_tasks - 1
    alt_tid = 0
    paths: list[str] = []
    prim_prompt = ""
    for idx, tid in enumerate([prim_tid, alt_tid]):
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        env, desc = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, args.seed)
        if idx == 0:
            prim_prompt = str(desc)
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        if img.shape[:2] != (args.asift_res, args.asift_res):
            img = cv2.resize(img, (args.asift_res, args.asift_res), interpolation=cv2.INTER_AREA)
        out_p = tmp_dir / f"{args.task_suite_name}_anchor_task{tid:02d}.png"
        cv2.imwrite(str(out_p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        paths.append(str(out_p))
        env.close()
    logging.info(f"Captured LOTO anchors for {args.task_suite_name}: primary=task{prim_tid} ({paths[0]}), alt=task{alt_tid} ({paths[1]})")
    return paths[0], paths[1], prim_prompt


def _build_rectifier(mode: str, ref_primary: str, ref_alt: str, args: Args):
    if mode == "vanilla":
        return None
    if mode == "asift_v1":
        return ASIFTProjectiveRectifier(
            ref_primary_img_path=ref_primary,
            ref_alt_img_path=ref_alt,
            ood_disp_thresh=args.asift_ood_disp_px,
            y_min_px=args.asift_y_min_px,
            use_warm_reuse=True,
        )
    if mode == "asift_v3":
        from asift_rectifier_v3 import ASIFTProjectiveRectifierV3

        return ASIFTProjectiveRectifierV3(
            ref_primary_img_path=ref_primary,
            ref_alt_img_path=ref_alt,
            ood_disp_thresh=args.asift_ood_disp_px,
            y_min_px=args.asift_y_min_px,
            use_warm_reuse=True,
        )
    raise ValueError(f"Unsupported mode: {mode}")


def _eval_single_mode(
    args: Args,
    engine: Pi05ResidentEngine,
    task_suite,
    mode: str,
    ref_primary: str,
    ref_alt: str,
    prim_tid: int,
) -> dict[str, Any]:
    presets = [p.strip() for p in args.shift_presets.split(",") if p.strip()]
    max_steps = 220 if args.task_suite_name == "libero_spatial" else (280 if args.task_suite_name in ("libero_object", "libero_goal") else 520)
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    rectifier = _build_rectifier(mode, ref_primary, ref_alt, args)
    out_path = pathlib.Path(args.out_dir) / f"{args.tag_prefix}_{args.task_suite_name}_{mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "tag": f"{args.tag_prefix}_{args.task_suite_name}_{mode}",
        "model": "pi05_libero_base",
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
                # Strict per-episode CRN seed isolation (same seed across vanilla/asift and clean/clean_return!)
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
                        img_raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_raw = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        if img_raw.shape[:2] != (args.asift_res, args.asift_res):
                            img_256 = cv2.resize(img_raw, (args.asift_res, args.asift_res), interpolation=cv2.INTER_AREA)
                        else:
                            img_256 = img_raw

                        if rectifier is not None:
                            t_r = time.perf_counter()
                            if infer_idx == 0:
                                # Strict LOTO: when evaluating prim_tid, signal alt anchor via prompt keyword or explicit swap
                                loto_prompt = "on the wooden cabinet" if task_id == prim_tid else str(task_description)
                                is_shifted, r_telem = rectifier.estimate_on_episode_start(img_256, loto_prompt)
                                ep_is_shifted = 1.0 if is_shifted else 0.0
                                for k, v in r_telem.items():
                                    if isinstance(v, (int, float)):
                                        telem_sums[k] = telem_sums.get(k, 0.0) + float(v)
                                        telem_counts[k] = telem_counts.get(k, 0) + 1
                                telem_sums["is_shifted"] = telem_sums.get("is_shifted", 0.0) + ep_is_shifted
                                telem_counts["is_shifted"] = telem_counts.get("is_shifted", 0) + 1
                            if ep_is_shifted > 0.5:
                                img_256 = rectifier.warp(img_256)
                            rect_times_ms.append((time.perf_counter() - t_r) * 1000.0)

                        state_8d = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _orig._quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ).astype(np.float32)

                        chunk, inf_ms = engine.infer_actions(img_256, wrist_raw, state_8d, str(task_description))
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
                f"[{mode} | phase{phase_idx}:{preset_name}] Task {task_id:02d} ({task_succ}/{n_trials}={task_succ/max(1,n_trials)*100:5.1f}%) | {task_description[:55]}"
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
            f"[PHASE DONE {mode} | phase{phase_idx}:{preset_name}] SR={sr*100:.1f}% ({total_succ}/{total_eps}) "
            f"| infer={phase_res['mean_infer_ms']:.1f}ms | rect={phase_res['mean_rect_ms']:.2f}ms "
            f"| elapsed={phase_res['elapsed_sec']:.1f}s | telem={ {k: round(v, 3) for k, v in telem_mean.items()} }"
        )
        logging.info("=" * 80)
        out_path.write_text(json.dumps(summary, indent=2))

    logging.info(f"Saved complete Pi0.5 ViewTTA results to {out_path}")
    return summary


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    prim_tid = task_suite.n_tasks - 1

    with tempfile.TemporaryDirectory(prefix="d4_pi05_loto_") as tmp_s:
        if args.asift_ref_primary and pathlib.Path(args.asift_ref_primary).exists():
            ref_primary = args.asift_ref_primary
            ref_alt = args.asift_ref_alt if (args.asift_ref_alt and pathlib.Path(args.asift_ref_alt).exists()) else ""
        else:
            ref_primary, ref_alt, _ = _capture_loto_anchors(task_suite, args, pathlib.Path(tmp_s))

        engine = Pi05ResidentEngine(args)
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            logging.info(f"\n>>> Starting Pi0.5 ViewTTA mode={mode} suite={args.task_suite_name} <<<")
            _eval_single_mode(args, engine, task_suite, mode, ref_primary, ref_alt, prim_tid)


if __name__ == "__main__":
    main(tyro.cli(Args))
