#!/usr/bin/env python3
"""
Idea 5 Pilot: Test-Time Proprioceptive-Visual Conflict & Modality Hijacking
in Pretrained Flow-Matching VLAs (SmolVLA 0.45B vs. pi0.5 3.3B).

Strict FP32, official LIBERO alignment (180-deg flip on both cameras,
replan_steps=10, 8D state = [eef_pos(3), quat2axisangle(3), gripper_qpos(2)]),
and bit-exact per-episode Common Random Numbers (CRN).

Single-process resident model evaluates multiple proprioceptive corruption modes
while keeping RGB vision (agentview + eye_in_hand) 100% CLEAN and unperturbed,
and logs 0ms intrinsic flow-curvature / velocity mismatch telemetry.
"""
import dataclasses
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import tyro

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("idea05_proprio_pilot")


@dataclasses.dataclass
class Args:
    model: str = "smolvla"  # "smolvla" or "pi05"
    suite: str = "libero_spatial"
    num_trials: int = 3
    seed: int = 7
    replan_steps: int = 10
    max_steps: int = 220
    num_steps_wait: int = 10
    modes: str = "clean,pos_4cm,pos_8cm,pos_z4cm,rot_20deg,grip_open,grip_closed,state_zero"
    out_json: str = "/root/autodl-tmp/vla_shared/exp_d5_proprio/pilot_smolvla_spatial.json"
    device: str = "cuda"


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


def corrupt_state(state: np.ndarray, mode: str) -> np.ndarray:
    """Apply physical test-time proprioceptive sensor bias while keeping RGB clean."""
    s = state.astype(np.float32).copy()
    if mode == "clean":
        return s
    if mode == "pos_2cm":
        s[0] += 0.02; s[1] -= 0.02
    elif mode == "pos_4cm":
        s[0] += 0.04; s[1] -= 0.04
    elif mode == "pos_8cm":
        s[0] += 0.08; s[1] -= 0.08
    elif mode == "pos_z4cm":
        s[2] += 0.04
    elif mode == "rot_20deg":
        s[5] += math.radians(20.0)
    elif mode == "grip_open":
        s[6] = 0.04; s[7] = -0.04
    elif mode == "grip_closed":
        s[6] = 0.0; s[7] = 0.0
    elif mode == "state_zero":
        s[:] = 0.0
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return s


def resize_chw_float(img_hwc_uint8: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    # Official LIBERO 180-deg flip
    img = np.ascontiguousarray(img_hwc_uint8[::-1, ::-1])
    if img.shape[0] != size or img.shape[1] != size:
        img = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    return np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))


class SmolVLAResident:
    def __init__(self, device: str):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        model_path = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
        t0 = time.time()
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(model_path).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=model_path)
        logger.info(f"Loaded SmolVLA FP32 in {time.time()-t0:.2f}s")

    @torch.no_grad()
    def predict_chunk(self, agent_img: np.ndarray, wrist_img: np.ndarray, state_8d: np.ndarray, task_str: str, rng_seed: int) -> Tuple[np.ndarray, float]:
        img180 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        wrist180 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        raw = {
            "observation.images.image": torch.from_numpy(img180).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(wrist180).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_8d.astype(np.float32)),
            "task": str(task_str),
        }
        batch = self.pre(raw)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]

        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        cfg = self.policy.config
        model = self.policy.model
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device=self.device, dtype=torch.float32)

        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=cfg.use_cache,
        )

        num_steps = cfg.num_steps
        dt = -1.0 / num_steps
        x_t = noise.clone()
        x0_first = None
        for step in range(num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.full((1,), t_val, dtype=torch.float32, device=self.device)
            v_t = model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=t_tensor,
            )
            if step == 0:
                x0_first = x_t - v_t
            x_t = x_t + dt * v_t

        act_dim = int(cfg.output_features["action"].shape[0])
        chunk_exec = self.post(x_t[0, :, :act_dim]).detach().cpu().numpy().astype(np.float32)
        x0_exec = self.post(x0_first[0, :, :act_dim]).detach().cpu().numpy().astype(np.float32)
        curv = float(np.mean(np.linalg.norm((x0_exec[:10, :3] - chunk_exec[:10, :3]), axis=-1)))
        return chunk_exec, curv


class Pi05Resident:
    def __init__(self, device: str):
        sys.path.insert(0, "/root/autodl-tmp/vla_shared/exp_d3_conformal")
        from pi05_probe import Pi05ProbeEngine
        t0 = time.time()
        self.device = torch.device(device)
        self.engine = Pi05ProbeEngine(
            model_path="/root/autodl-tmp/vla_shared/models/pi05_libero_base",
            device=device,
        )
        logger.info(f"Loaded Pi05Resident FP32 in {time.time()-t0:.2f}s")

    @torch.no_grad()
    def predict_chunk(self, agent_img: np.ndarray, wrist_img: np.ndarray, state_8d: np.ndarray, task_str: str, rng_seed: int) -> Tuple[np.ndarray, float]:
        img180 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        wrist180 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        res = self.engine.infer_with_signals(
            img_hwc=img180,
            wrist_hwc=wrist180,
            state_8=state_8d.astype(np.float32),
            prompt=task_str,
            episode_rng=g,
            compute_vel1_probe=False,
            compute_ode_probe=False,
            keep_kv=False,
        )
        return res.actions.astype(np.float32), float(res.signals.get("curv_pos_l2", 0.0))


def main(args: Args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    engine = SmolVLAResident(args.device) if args.model == "smolvla" else Pi05Resident(args.device)

    bench = benchmark.get_benchmark_dict()[args.suite]()
    num_tasks = bench.n_tasks
    summary = {
        "model": args.model,
        "suite": args.suite,
        "num_trials": args.num_trials,
        "seed": args.seed,
        "modes": {},
    }

    for mode in modes:
        t_mode = time.time()
        ep_records = []
        succ_tot = 0
        curvs_all = []
        for task_id in range(num_tasks):
            task = bench.get_task(task_id)
            task_str = task.language
            init_states = bench.get_task_init_states(task_id)
            bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_heights=256,
                camera_widths=256,
            )
            try:
                for ep_idx in range(args.num_trials):
                    ep_seed = args.seed * 10000 + task_id * 100 + ep_idx
                    env.seed(ep_seed)
                    env.reset()
                    obs = env.set_init_state(init_states[ep_idx % len(init_states)])
                    dummy_act = [0.0] * 6 + [-1.0]
                    for _ in range(args.num_steps_wait):
                        obs, _, _, _ = env.step(dummy_act)

                    done = False
                    t = 0
                    action_queue = []
                    ep_curvs = []
                    call_idx = 0
                    while t < args.max_steps:
                        if not action_queue:
                            raw_state = np.concatenate([
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"],
                            ]).astype(np.float32)
                            fed_state = corrupt_state(raw_state, mode)
                            chunk, curv = engine.predict_chunk(
                                obs["agentview_image"],
                                obs["robot0_eye_in_hand_image"],
                                fed_state,
                                task_str,
                                rng_seed=ep_seed * 100 + call_idx,
                            )
                            call_idx += 1
                            ep_curvs.append(curv)
                            action_queue = list(chunk[:args.replan_steps])
                        act = action_queue.pop(0)
                        obs, reward, done, info = env.step(act.tolist())
                        t += 1
                        if done:
                            break
                    succ = bool(done)
                    if succ:
                        succ_tot += 1
                    mc = float(np.mean(ep_curvs)) if ep_curvs else 0.0
                    curvs_all.append(mc)
                    ep_records.append({
                        "task_id": task_id,
                        "ep_idx": ep_idx,
                        "success": succ,
                        "steps": t,
                        "mean_curv": mc,
                    })
            finally:
                env.close()

        n_eps = len(ep_records)
        sr = succ_tot / max(n_eps, 1)
        summary["modes"][mode] = {
            "n": n_eps,
            "succ": succ_tot,
            "sr_pct": round(100.0 * sr, 2),
            "mean_curv": round(float(np.mean(curvs_all)), 4) if curvs_all else 0.0,
            "mean_steps": round(float(np.mean([e["steps"] for e in ep_records])), 1),
            "elapsed_s": round(time.time() - t_mode, 1),
            "episodes": ep_records,
        }
        logger.info(
            f"[{args.model} | {mode:11s}] SR={100*sr:5.1f}% ({succ_tot}/{n_eps}) | "
            f"MeanCurv={summary['modes'][mode]['mean_curv']:.4f} | Steps={summary['modes'][mode]['mean_steps']:.1f} | "
            f"wall={summary['modes'][mode]['elapsed_s']:.1f}s"
        )

        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    logger.info(f"ALL MODES DONE -> {args.out_json}")


if __name__ == "__main__":
    main(tyro.cli(Args))
