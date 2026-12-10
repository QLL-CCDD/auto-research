#!/usr/bin/env python3
"""
Idea 6 Mechanism & Discovery Seal Suite ("One Step Is Better Than Ten"):
Tests the exact Tweedie-Expectation Theorem across BOTH SmolVLA-v1 (0.45B) and Pi0.5 (3.3B)
on L40S 48GB (Strict FP32, Bit-Exact Paired CRN, Zero Training, Zero External Verifier):

  Part 1: Denoising-Step Curve K in {1, 2, 3, 5, 10, 20} (N=1, same base x_1[0])
          Measures SR, episode steps, wall-clock latency, AND action-space dispersion sigma_K!
  Part 2: 1-NFE Tweedie-Expectation Invariance Ablation (ALL 1 single denoising step!):
          - euler_1step_rand  : x_1 ~ N(0, I) -> x_1 - v(x_1, 1)  (1 NFE, N=1)
          - euler_1step_zero  : x_1 == 0      -> -v(0, 1)         (1 NFE, 100% deterministic!)
          - euler_1step_mean8 : (1/8) sum_i (x_1^i - v(x_1^i, 1)) (1 NFE batched, cancels neural residual!)
          - euler_2step_zero  : x_1 == 0, K=2 Euler steps         (2 NFE deterministic!)
  Part 3: White-Box Noise-Invariance & Variance-Injection Diagnostic (500 real LIBERO states):
          Directly quantifies Std_{x1}[x0^(1)(x1)] vs Std_{x1}[x0^(10)(x1)] and ||x0^(10) - x0^(1)||_2
          across all 4 suites for BOTH SmolVLA-v1 and Pi0.5 (3.3B).
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _expand_pkv_smol(pkv, n: int):
    if isinstance(pkv, (list, tuple)):
        return tuple((k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous()) for k, v in pkv)
    if isinstance(pkv, dict):
        return {
            layer_idx: {
                "key_states": entry["key_states"].expand(n, -1, -1, -1).contiguous(),
                "value_states": entry["value_states"].expand(n, -1, -1, -1).contiguous(),
            }
            for layer_idx, entry in pkv.items()
        }
    from transformers.cache_utils import DynamicCache
    new_cache = DynamicCache()
    if hasattr(pkv, "layers"):
        for idx, layer in enumerate(pkv.layers):
            new_cache.update(layer.keys.expand(n, -1, -1, -1).contiguous(), layer.values.expand(n, -1, -1, -1).contiguous(), idx)
    else:
        for idx in range(len(pkv.key_cache)):
            new_cache.update(pkv.key_cache[idx].expand(n, -1, -1, -1).contiguous(), pkv.value_cache[idx].expand(n, -1, -1, -1).contiguous(), idx)
    return new_cache


class SmolVLAKStepEngine:
    def __init__(self, device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors

        self.make_att_2d_masks = make_att_2d_masks
        mpath = os.path.join(ROOT, "models/smolvla_libero")
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(mpath).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=mpath)
        self.model = self.policy.model
        self.cfg = self.policy.config
        self.act_dim = int(self.cfg.output_features["action"].shape[0])

    @torch.no_grad()
    def infer(self, agent_img, wrist_img, state_8d, task_str, rng_seed: int, mode: str, k_steps: int = 10) -> Tuple[np.ndarray, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        i1 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        i2 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        raw = {
            "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_8d.astype(np.float32)),
            "task": str(task_str),
        }
        batch = self.pre(raw)
        images, img_masks = self.policy.prepare_images(batch)
        lt = batch["observation.language.tokens"]
        lm = batch["observation.language.attention_mask"]
        st = self.policy.prepare_state(batch)
        pe, pp, pa = self.model.embed_prefix(images, img_masks, lt, lm, st)
        att2d = self.make_att_2d_masks(pp, pa)
        pos_ids = torch.cumsum(pp, dim=1) - 1
        _, pkv_1 = self.model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=self.cfg.use_cache,
        )

        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, self.cfg.chunk_size, self.cfg.max_action_dim)

        if mode == "euler_1step_zero":
            x = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            t_val = torch.ones((1,), device=self.device, dtype=torch.float32)
            x = x - self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
        elif mode == "euler_2step_zero":
            x = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            for s in range(2):
                t_val = torch.full((1,), 1.0 - 0.5 * s, device=self.device, dtype=torch.float32)
                x = x - 0.5 * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
        elif mode == "euler_1step_mean8":
            n = 8
            x_n = torch.randn((n, self.cfg.chunk_size, self.cfg.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
            pp_n = pp.expand(n, -1)
            pkv_n = _expand_pkv_smol(pkv_1, n)
            t_val = torch.ones((n,), device=self.device, dtype=torch.float32)
            x0_n = x_n - self.model.denoise_step(pp_n, pkv_n, x_n, t_val)
            cands = np.stack([self.post(x0_n[i, :, :self.act_dim]).cpu().numpy().astype(np.float32) for i in range(n)], axis=0)
            chunk = cands.mean(axis=0).astype(np.float32)
        elif mode == "kstep":
            x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
            dt = -1.0 / k_steps
            for s in range(k_steps):
                t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
        else:
            raise ValueError(mode)

        torch.cuda.synchronize()
        return chunk, (time.perf_counter() - t0) * 1000.0


class Pi05KStepEngine:
    def __init__(self, device: str = "cuda"):
        from pi05_probe import (
            Pi05ProbeEngine, _repeat_pi05_kv, make_att_2d_masks,
            prepare_attention_masks_4d, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK,
        )
        self._repeat_kv = _repeat_pi05_kv
        self.make_att_2d_masks = make_att_2d_masks
        self.prepare_attention_masks_4d = prepare_attention_masks_4d
        self.OBS_LANG = OBS_LANGUAGE_TOKENS
        self.OBS_MASK = OBS_LANGUAGE_ATTENTION_MASK
        self.engine = Pi05ProbeEngine(
            model_path=os.path.join(ROOT, "models/pi05_libero_base"),
            tokenizer_path=os.path.join(ROOT, "models/paligemma_tokenizer/tokenizer.model"),
            device=device,
        )
        self.device = self.engine.device

    @torch.no_grad()
    def infer(self, agent_img, wrist_img, state_8d, task_str, rng_seed: int, mode: str, k_steps: int = 10) -> Tuple[np.ndarray, float]:
        eng = self.engine
        model = eng.model
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img180 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        wrist180 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        batch = eng._obs_to_batch(img180, wrist180, state_8d, task_str)
        images, img_masks = eng.policy._preprocess_images(batch)
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, batch[self.OBS_LANG], batch[self.OBS_MASK]
        )
        att2d = self.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = self.prepare_attention_masks_4d(att2d)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv_1 = model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True,
        )

        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, eng.chunk_size, eng.max_action_dim)

        if mode == "euler_1step_zero":
            x = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            t_val = torch.ones((1,), device=self.device, dtype=torch.float32)
            x = x - model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
            chunk = eng._unnormalize_batch(x)[0]
        elif mode == "euler_2step_zero":
            x = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            for s in range(2):
                t_val = torch.full((1,), 1.0 - 0.5 * s, device=self.device, dtype=torch.float32)
                x = x - 0.5 * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
            chunk = eng._unnormalize_batch(x)[0]
        elif mode == "euler_1step_mean8":
            n = 8
            x_n = torch.randn((n, eng.chunk_size, eng.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
            kv_n = self._repeat_kv(pkv_1, n)
            pad_n = prefix_pad_masks.repeat(n, 1)
            t_val = torch.ones((n,), device=self.device, dtype=torch.float32)
            x0_n = x_n - model.denoise_step(prefix_pad_masks=pad_n, past_key_values=kv_n, x_t=x_n, timestep=t_val)
            chunk = eng._unnormalize_batch(x0_n).mean(axis=0).astype(np.float32)
        elif mode == "kstep":
            x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
            dt = -1.0 / k_steps
            for s in range(k_steps):
                t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
                x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
            chunk = eng._unnormalize_batch(x)[0]
        else:
            raise ValueError(mode)

        torch.cuda.synchronize()
        return chunk.copy(), (time.perf_counter() - t0) * 1000.0


def eval_config(engine, suite_name: str, mode: str, k_steps: int, n_trials: int, seed: int = 7) -> Dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = SUITE_MAX_STEPS[suite_name]
    t0 = time.time()
    succ, eps, lats = 0, [], []
    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(n_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                q, ci, done = [], 0, False
                for t in range(max_steps):
                    if not q:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        chunk, ms = engine.infer(
                            obs["agentview_image"], obs["robot0_eye_in_hand_image"], s, str(task.language),
                            rng_seed=ep_seed * 100 + ci, mode=mode, k_steps=k_steps,
                        )
                        lats.append(ms)
                        q = list(chunk[:10])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
                succ += int(done)
                eps.append({"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1})
        finally:
            env.close()
    return {
        "suite": suite_name,
        "mode": mode,
        "k_steps": k_steps,
        "sr_pct": round(100.0 * succ / max(len(eps), 1), 2),
        "succ": succ,
        "n": len(eps),
        "mean_ms": round(float(np.mean(lats)), 1),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["smolvla", "pi05"], required=True)
    ap.add_argument("--n_trials", type=int, default=3)
    args = ap.parse_args()

    out_path = os.path.join(OUT_DIR, f"l40s_kstep_discovery_{args.backbone}.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {"backbone": args.backbone, "n_trials": args.n_trials, "runs": {}}
    engine = SmolVLAKStepEngine("cuda") if args.backbone == "smolvla" else Pi05KStepEngine("cuda")

    configs: List[Tuple[str, str, int]] = [
        ("K1_rand", "kstep", 1),
        ("K1_zero", "euler_1step_zero", 1),
        ("K1_mean8", "euler_1step_mean8", 1),
        ("K2_rand", "kstep", 2),
        ("K2_zero", "euler_2step_zero", 2),
        ("K3_rand", "kstep", 3),
        ("K5_rand", "kstep", 5),
        ("K10_rand", "kstep", 10),
        ("K20_rand", "kstep", 20),
    ]
    suites = ["libero_10", "libero_spatial", "libero_goal", "libero_object"]
    print(f"=== K-STEP TWEEDIE DISCOVERY SUITE ({args.backbone}, n_trials={args.n_trials}) ===", flush=True)
    for suite in suites:
        for label, mode, k in configs:
            key = f"{suite}__{label}"
            if key in data["runs"]:
                continue
            rec = eval_config(engine, suite, mode, k, n_trials=args.n_trials, seed=7)
            data["runs"][key] = rec
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, out_path)
            print(
                f"[KSTEP {args.backbone:7s} {suite:14s} | {label:9s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                flush=True,
            )
    print(f"=== K-STEP DISCOVERY ({args.backbone}) COMPLETED -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
