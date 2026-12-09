#!/usr/bin/env python3
"""
Idea 6 Cross-Backbone Pilot: Verifier-Free Flow-Geometry Test-Time Scaling on Pi0.5 (3.3B).
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared PaliGemma Prefix KV-Cache.

Tests 7 verifier-free strategies on the EXACT SAME N=8 base noise bank per replanning step:
  1) vanilla       : N=1 baseline (x_1[0])
  2) mean_bon      : N=8 action-space arithmetic mean (multimodal off-manifold collapse test)
  3) medoid_bon    : N=8 action-space weighted L2 geometric medoid (consensus baseline)
  4) ot_energy_min : Ours (Benamou-Brenier Dynamic OT Excess Energy = pathwise velocity variance Var_k(v_k))
  5) straight_min  : Ours (1-step terminal flow curvature ||(x1 - v1) - x0||_2)
  6) straight_max  : Reverse causal ablation (argmax flow curvature on exact same N=8 particles!)
  7) bid_coh       : ICLR 2025 Bidirectional Decoding backward-coherence selector

Evaluates on LIBERO-10 (hardest long-horizon, 10 tasks x 3 eps = 30 paired CRN eps) first!
"""
import dataclasses
import json
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import tyro

sys.path.insert(0, "/root/autodl-tmp/vla_shared/exp_d3_conformal")
from pi05_probe import Pi05ProbeEngine, _repeat_pi05_kv, make_att_2d_masks, prepare_attention_masks_4d, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, quat2axisangle


@dataclasses.dataclass
class Args:
    suite: str = "libero_10"
    n_trials: int = 3       # 10 tasks x 3 eps = 30 paired CRN episodes
    n_samples: int = 8
    seed: int = 7
    replan_steps: int = 10
    max_steps: int = 520
    num_steps_wait: int = 10
    out_json: str = "/root/autodl-tmp/vla_shared/exp_d6_flow_tts/pilot_pi05_libero10_flow_tts.json"
    device: str = "cuda"


@torch.no_grad()
def pi05_flow_tts_infer(
    engine: Pi05ProbeEngine,
    img_hwc: np.ndarray,
    wrist_hwc: np.ndarray,
    state_8: np.ndarray,
    prompt: str,
    rng_seed: int,
    method: str,
    n_samples: int,
    prev_tail: Optional[np.ndarray],
    replan_steps: int,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    model = engine.model
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    batch = engine._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
    images, img_masks = engine.policy._preprocess_images(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4d = prepare_attention_masks_4d(att2d)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv_1 = model.paligemma_with_expert.forward(
        attention_mask=att4d, position_ids=pos_ids, past_key_values=None,
        inputs_embeds=[prefix_embs, None], use_cache=True,
    )

    g = torch.Generator(device=engine.device).manual_seed(rng_seed)
    noise_bank = torch.randn(
        (n_samples, engine.chunk_size, engine.max_action_dim),
        generator=g, device=engine.device, dtype=torch.float32,
    )
    dt = -1.0 / engine.num_steps
    diag: Dict[str, float] = {}

    if method == "vanilla":
        x = noise_bank[:1].clone()
        for step in range(engine.num_steps):
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
            x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_tensor)
        chunk = engine._unnormalize_batch(x)[0]
        torch.cuda.synchronize()
        return chunk, (time.perf_counter() - t0) * 1000.0, diag

    # Shared PaliGemma KV batched ODE across all N particles!
    kv_n = _repeat_pi05_kv(pkv_1, n_samples)
    pad_n = prefix_pad_masks.repeat(n_samples, 1)
    x_n = noise_bank.clone()
    v_sum = torch.zeros((n_samples, replan_steps, engine.action_dim), dtype=torch.float32, device=engine.device)
    v_sq_sum = torch.zeros((n_samples, replan_steps, engine.action_dim), dtype=torch.float32, device=engine.device)
    x0_1step = None

    for step in range(engine.num_steps):
        t_tensor = torch.full((n_samples,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
        v_t = model.denoise_step(prefix_pad_masks=pad_n, past_key_values=kv_n, x_t=x_n, timestep=t_tensor)
        if step == 0:
            x0_1step = x_n - v_t
        v_sub = v_t[:, :replan_steps, :engine.action_dim]
        v_sum += v_sub
        v_sq_sum += v_sub * v_sub
        x_n = x_n + dt * v_t

    cands = engine._unnormalize_batch(x_n)  # (N, chunk_size, 7)
    # 1) Benamou-Brenier Dynamic OT Excess Kinetic Energy: E_OT = (1/K) sum ||v_k||^2 - ||(1/K) sum v_k||^2 >= 0
    K = float(engine.num_steps)
    v_mean = v_sum / K
    ot_excess = ((v_sq_sum / K) - (v_mean * v_mean)).clamp(min=0.0).sum(dim=(1, 2)).cpu().numpy()
    # 2) Terminal 1-step Flow Straightness Defect (in normalized action space over replan horizon)
    curv = torch.linalg.norm((x0_1step - x_n)[:, :replan_steps, :engine.action_dim].reshape(n_samples, -1), dim=-1).cpu().numpy()
    diag["ot_min"] = float(ot_excess.min())
    diag["ot_max"] = float(ot_excess.max())
    diag["curv_min"] = float(curv.min())
    diag["curv_max"] = float(curv.max())

    if method == "mean_bon":
        chunk = cands.mean(axis=0).astype(np.float32)
    elif method == "medoid_bon":
        w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        flat = (cands[:, :replan_steps, :] * w[None, None, :]).reshape(n_samples, -1)
        dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).mean(axis=1)
        chunk = cands[int(np.argmin(dists))]
    elif method == "ot_energy_min":
        chunk = cands[int(np.argmin(ot_excess))]
    elif method == "ot_basin_mean":
        i_star = int(np.argmin(ot_excess))
        flat = cands[:, :replan_steps, :].reshape(n_samples, -1)
        d_star = np.linalg.norm(flat - flat[i_star : i_star + 1], axis=-1)
        diam = float(d_star.max())
        if diam < 1e-8:
            chunk = cands[i_star]
        else:
            in_b = d_star <= (0.5 * diam)
            in_b[i_star] = True
            e_sub = ot_excess[in_b]
            e_scale = float(np.std(ot_excess)) + 1e-6
            w = np.exp(np.clip(-(e_sub - float(e_sub.min())) / e_scale, -20.0, 0.0))
            w = w / (w.sum() + 1e-12)
            chunk = np.tensordot(w, cands[in_b], axes=(0, 0)).astype(np.float32)
            diag["basin_size"] = float(in_b.sum())
            diag["action_diam"] = diam
    elif method == "ot_energy_max":
        chunk = cands[int(np.argmax(ot_excess))]
    elif method == "straight_min":
        chunk = cands[int(np.argmin(curv))]
    elif method == "straight_max":
        chunk = cands[int(np.argmax(curv))]
    elif method == "bid_coh":
        if prev_tail is None:
            chunk = cands[int(np.argmin(ot_excess))]
        else:
            L = min(len(prev_tail), replan_steps)
            coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
            chunk = cands[int(np.argmin(coh))]
    else:
        raise ValueError(method)

    torch.cuda.synchronize()
    return chunk.copy(), (time.perf_counter() - t0) * 1000.0, diag


def main(args: Args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    engine = Pi05ProbeEngine(device=args.device)
    bench = benchmark.get_benchmark_dict()[args.suite]()

    methods = [
        "vanilla",
        "ot_energy_min",
        "ot_basin_mean",
        "straight_min",
        "ot_energy_max",
        "medoid_bon",
        "mean_bon",
        "bid_coh",
    ]
    out = {"config": dataclasses.asdict(args), "results": {}}
    t_all = time.time()

    for method in methods:
        t0 = time.time()
        succ, eps, lats = 0, [], []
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
                            img180 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                            wrist180 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                            chunk, ms, _ = pi05_flow_tts_infer(
                                engine, img180, wrist180, s, str(task.language),
                                rng_seed=ep_seed * 100 + ci,
                                method=method, n_samples=args.n_samples,
                                prev_tail=prev_tail, replan_steps=args.replan_steps,
                            )
                            lats.append(ms)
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
        mean_ms = round(float(np.mean(lats)), 1)
        mean_steps = round(float(np.mean([e["steps"] for e in eps])), 1)
        rec = {"sr_pct": sr, "succ": succ, "n": len(eps), "mean_ms": mean_ms, "mean_steps": mean_steps, "wall_s": round(time.time() - t0, 1), "episodes": eps}
        out["results"][method] = rec
        van_sr = out["results"]["vanilla"]["sr_pct"]
        print(f"  [pi05 {args.suite} | {method:14s}] SR={sr:5.1f}% ({succ:2d}/{len(eps)}) | delta={sr - van_sr:+5.1f}pp | lat={mean_ms:5.1f}ms | steps={mean_steps:5.1f} | wall={rec['wall_s']:.1f}s", flush=True)
        out["total_wall_s"] = round(time.time() - t_all, 1)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)

    print(f"=== PI05 FLOW-TTS PILOT DONE ({out['total_wall_s']}s) -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
