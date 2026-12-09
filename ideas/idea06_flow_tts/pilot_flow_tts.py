#!/usr/bin/env python3
"""
Idea 6 Pilot: Verifier-Free Geometry-Guided Test-Time Scaling for Flow-Matching VLAs (Flow-TTS).
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared Prefix KV-Cache.

Tests 8 test-time scaling / noise-selection strategies on the EXACT SAME N=8 base noise bank per step:
  1) vanilla       : N=1 baseline (x_1[0])
  2) mean_bon      : N=8 action-space arithmetic mean (multimodal collapse baseline)
  3) medoid_bon    : N=8 action-space L2 geometric medoid (consensus baseline)
  4) bid_coh       : N=8 Bidirectional Decoding backward-coherence selector (ICLR 2025 style)
  5) straight_min  : Ours-Full — pick single on-manifold sample with MINIMUM ODE flow curvature ||x0^(1) - x0||
  6) straight_max  : Reverse causal ablation — pick MAXIMUM ODE flow curvature (must degrade if straightness=quality!)
  7) fast_2step    : Ours-Fast (~1.15x) — 2-step velocity straightness prescreen (t=1.0 -> 0.5) to pick Top-1, then finish ODE
  8) hybrid_geo_bid: Ours-Hybrid — rank-normalized flow straightness + temporal boundary coherence (zero-tuning)

Evaluates on two polar-opposite LIBERO suites first:
  - libero_spatial (20 CRN eps: where Medoid shines -> can Straightness match/beat at ~1.15x?)
  - libero_goal    (20 CRN eps: where Medoid HURTS -5pp -> does Straightness eliminate consensus collapse?)
Incremental JSON flush after every strategy!
"""
import dataclasses
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import tyro


@dataclasses.dataclass
class Args:
    suites: Tuple[str, ...] = ("libero_spatial", "libero_goal")
    n_trials: int = 2       # 10 tasks x 2 eps = 20 paired CRN episodes per suite (fast 20-min Go/No-Go pilot!)
    n_samples: int = 8
    seed: int = 7
    replan_steps: int = 10
    max_steps: int = 240
    num_steps_wait: int = 10
    out_json: str = "/root/autodl-tmp/vla_shared/exp_d6_flow_tts/pilot_smolvla_flow_tts.json"
    device: str = "cuda"


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _expand_pkv(pkv, n: int):
    """Expand batch=1 DynamicCache / tuple KV cache to batch=n cleanly without re-running VLM."""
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
    # transformers DynamicCache
    from transformers.cache_utils import DynamicCache
    new_cache = DynamicCache()
    if hasattr(pkv, "layers"):
        for idx, layer in enumerate(pkv.layers):
            new_cache.update(
                layer.keys.expand(n, -1, -1, -1).contiguous(),
                layer.values.expand(n, -1, -1, -1).contiguous(),
                idx,
            )
    else:
        for idx in range(len(pkv.key_cache)):
            new_cache.update(
                pkv.key_cache[idx].expand(n, -1, -1, -1).contiguous(),
                pkv.value_cache[idx].expand(n, -1, -1, -1).contiguous(),
                idx,
            )
    return new_cache


class SmolVLAFlowTTSEngine:
    def __init__(self, device: str):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors

        self.make_att_2d_masks = make_att_2d_masks
        mpath = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
        t0 = time.time()
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(mpath).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=mpath)
        self.model = self.policy.model
        self.cfg = self.policy.config
        self.act_dim = int(self.cfg.output_features["action"].shape[0])
        self.num_steps = int(self.cfg.num_steps)
        print(f"Loaded SmolVLAFlowTTSEngine FP32 in {time.time()-t0:.2f}s (K={self.num_steps})", flush=True)

    @torch.no_grad()
    def infer(
        self,
        agent_img: np.ndarray,
        wrist_img: np.ndarray,
        state_8d: np.ndarray,
        task_str: str,
        rng_seed: int,
        method: str,
        n_samples: int,
        prev_tail: Optional[np.ndarray],
        replan_steps: int,
    ) -> Tuple[np.ndarray, float, Dict[str, float]]:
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

        # Deterministic shared noise bank of size N (index 0 is identical to vanilla!)
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        noise_bank = torch.randn(
            (n_samples, self.cfg.chunk_size, self.cfg.max_action_dim),
            generator=g, device=self.device, dtype=torch.float32,
        )
        dt = -1.0 / self.num_steps
        diag: Dict[str, float] = {}

        if method == "vanilla":
            x = noise_bank[:1].clone()
            for s in range(self.num_steps):
                t_val = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            ms = (time.perf_counter() - t0) * 1000.0
            return chunk, ms, diag

        if method == "fast_2step":
            # Ultra-fast 2-step flow-straightness prescreen across N particles -> finish Top-1 only!
            pp_n = pp.expand(n_samples, -1)
            pkv_n = _expand_pkv(pkv_1, n_samples)
            x_n = noise_bank.clone()
            t1 = torch.full((n_samples,), 1.0, dtype=torch.float32, device=self.device)
            v1 = self.model.denoise_step(pp_n, pkv_n, x_n, t1)
            # Jump probe at t=0.5 along 1-step Euler line to measure velocity bend ||v(0.5) - v(1.0)||
            x_mid = x_n - 0.5 * v1
            t_mid = torch.full((n_samples,), 0.5, dtype=torch.float32, device=self.device)
            v_mid = self.model.denoise_step(pp_n, pkv_n, x_mid, t_mid)
            # Flow bend score strictly over real action dims (replan horizon)
            bend = torch.linalg.norm((v_mid - v1)[:, :replan_steps, :self.act_dim].reshape(n_samples, -1), dim=-1)
            best_i = int(torch.argmin(bend).item())
            diag["best_idx"] = float(best_i)
            diag["min_bend"] = float(bend[best_i].item())
            diag["mean_bend"] = float(bend.mean().item())
            # Finish remaining K-1 steps ONLY on the single selected particle using batch=1 KV!
            x = (noise_bank[best_i : best_i + 1] + dt * v1[best_i : best_i + 1]).clone()
            for s in range(1, self.num_steps):
                t_val = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            ms = (time.perf_counter() - t0) * 1000.0
            return chunk, ms, diag

        # Full N-sample shared-KV batched ODE integration
        pp_n = pp.expand(n_samples, -1)
        pkv_n = _expand_pkv(pkv_1, n_samples)
        x_n = noise_bank.clone()
        v_prev = None
        path_bend = torch.zeros(n_samples, dtype=torch.float32, device=self.device)
        x0_1step = None
        for s in range(self.num_steps):
            t_val = torch.full((n_samples,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
            v = self.model.denoise_step(pp_n, pkv_n, x_n, t_val)
            if s == 0:
                x0_1step = x_n - v  # 1-step linear Tweedie/Euler terminal projection
            else:
                path_bend += torch.linalg.norm((v - v_prev)[:, :replan_steps, :self.act_dim].reshape(n_samples, -1), dim=-1)
            v_prev = v
            x_n = x_n + dt * v

        # Post-process all N candidate chunks
        cands = np.stack([self.post(x_n[i, :, :self.act_dim]).cpu().numpy().astype(np.float32) for i in range(n_samples)], axis=0)
        # Intrinsic flow straightness / curvature per particle (in normalized action space)
        curv = torch.linalg.norm((x0_1step - x_n)[:, :replan_steps, :self.act_dim].reshape(n_samples, -1), dim=-1).cpu().numpy()
        bend_np = path_bend.cpu().numpy()
        diag["curv_min"] = float(curv.min())
        diag["curv_max"] = float(curv.max())
        diag["curv_std"] = float(curv.std())

        if method == "mean_bon":
            chunk = cands.mean(axis=0).astype(np.float32)
        elif method == "medoid_bon":
            flat = cands[:, :replan_steps, :].reshape(n_samples, -1)
            dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).sum(axis=1)
            best_i = int(np.argmin(dists))
            chunk = cands[best_i]
        elif method == "straight_min":
            best_i = int(np.argmin(curv))
            chunk = cands[best_i]
        elif method == "straight_max":
            best_i = int(np.argmax(curv))
            chunk = cands[best_i]
        elif method == "bend_min":
            best_i = int(np.argmin(bend_np))
            chunk = cands[best_i]
        elif method == "bid_coh":
            if prev_tail is None:
                # Step 0 fallback: medoid consensus
                flat = cands[:, :replan_steps, :].reshape(n_samples, -1)
                best_i = int(np.argmin(np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).sum(axis=1)))
            else:
                L = min(len(prev_tail), replan_steps)
                coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
                best_i = int(np.argmin(coh))
            chunk = cands[best_i]
        elif method == "hybrid_geo_bid":
            # Zero-tuning rank fusion of flow straightness (manifold quality) + backward coherence (temporal continuity)
            r_curv = np.argsort(np.argsort(curv)).astype(np.float32) / max(n_samples - 1, 1)
            if prev_tail is None:
                score = r_curv
            else:
                L = min(len(prev_tail), replan_steps)
                coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
                r_coh = np.argsort(np.argsort(coh)).astype(np.float32) / max(n_samples - 1, 1)
                score = 0.5 * r_curv + 0.5 * r_coh
            best_i = int(np.argmin(score))
            chunk = cands[best_i]
        else:
            raise ValueError(f"Unknown method: {method}")

        ms = (time.perf_counter() - t0) * 1000.0
        return chunk, ms, diag


def main(args: Args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    engine = SmolVLAFlowTTSEngine(args.device)
    bdict = benchmark.get_benchmark_dict()

    methods = [
        "vanilla",
        "medoid_bon",
        "straight_min",
        "fast_2step",
        "straight_max",
        "bid_coh",
        "hybrid_geo_bid",
        "mean_bon",
    ]

    out = {"config": dataclasses.asdict(args), "results": {}}
    t_all = time.time()

    for suite in args.suites:
        bench = bdict[suite]()
        out["results"][suite] = {}
        print(f"================ SUITE: {suite} (10 tasks x {args.n_trials} eps = {10*args.n_trials} CRN eps) ================", flush=True)
        for method in methods:
            t0 = time.time()
            succ = 0
            eps = []
            lat_all = []
            for tid in range(10):
                task = bench.get_task(tid)
                inits = bench.get_task_init_states(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                try:
                    for ep in range(args.n_trials):
                        ep_seed = args.seed * 10000 + tid * 100 + ep
                        env.seed(ep_seed); env.reset()
                        obs = env.set_init_state(inits[ep % len(inits)])
                        for _ in range(args.num_steps_wait):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        q, ci, done = [], 0, False
                        prev_tail = None
                        for t in range(args.max_steps):
                            if not q:
                                s = np.concatenate([
                                    obs["robot0_eef_pos"],
                                    quat2axisangle(obs["robot0_eef_quat"].copy()),
                                    obs["robot0_gripper_qpos"],
                                ]).astype(np.float32)
                                chunk, ms, _ = engine.infer(
                                    obs["agentview_image"], obs["robot0_eye_in_hand_image"],
                                    s, str(task.language),
                                    rng_seed=ep_seed * 100 + ci,
                                    method=method, n_samples=args.n_samples,
                                    prev_tail=prev_tail, replan_steps=args.replan_steps,
                                )
                                lat_all.append(ms)
                                prev_tail = chunk[args.replan_steps : 2 * args.replan_steps].copy()
                                q = list(chunk[:args.replan_steps])
                                ci += 1
                            obs, _, done, _ = env.step(q.pop(0).tolist())
                            if done:
                                break
                        succ += int(done)
                        eps.append({"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1})
                finally:
                    env.close()
            sr = round(100.0 * succ / max(len(eps), 1), 2)
            mean_ms = round(float(np.mean(lat_all)), 1)
            mean_steps = round(float(np.mean([e["steps"] for e in eps])), 1)
            rec = {
                "sr_pct": sr, "succ": succ, "n": len(eps),
                "mean_ms": mean_ms, "mean_steps": mean_steps,
                "wall_s": round(time.time() - t0, 1), "episodes": eps,
            }
            out["results"][suite][method] = rec
            van_sr = out["results"][suite]["vanilla"]["sr_pct"]
            print(
                f"  [{suite:14s} | {method:14s}] SR={sr:5.1f}% ({succ:2d}/{len(eps)}) | "
                f"delta={sr - van_sr:+5.1f}pp | lat={mean_ms:5.1f}ms | steps={mean_steps:5.1f} | wall={rec['wall_s']:.1f}s",
                flush=True,
            )
            out["total_wall_s"] = round(time.time() - t_all, 1)
            with open(args.out_json, "w") as f:
                json.dump(out, f, indent=2)

    print(f"=== IDEA 6 FLOW-TTS PILOT DONE ({out['total_wall_s']}s) -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
