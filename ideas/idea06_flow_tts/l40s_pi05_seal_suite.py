#!/usr/bin/env python3
"""
Idea 6 Flow-TTS (Tweedie-Proj) L40S 48GB Full Seal Suite — Pi0.5 (3.3B).
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared PaliGemma Prefix KV-Cache.

Runs 3 sequential publication-grade blocks with incremental JSON checkpointing (auto-resume safe):
  Block A: 4/4 All-LIBERO Main Table (Spatial, Object, Goal, LIBERO-10; 30 paired CRN eps/suite)
           8 methods on exact same N=8 noise bank:
             vanilla, tweedie_proj (Ours), tweedie_basin (Ours-Basin), tweedie_max (Reverse Causal!),
             euler_1step (1-step Tweedie Ablation), medoid_bon, mean_bon, bid_coh (ICLR'25)
  Block B: Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-10 (30 paired CRN eps)
           comparing tweedie_proj, tweedie_basin, tweedie_max, medoid_bon, mean_bon + latency scaling
  Block C: 3-Seed Stability (seeds=42, 123; seed=7 covered by Block A) on LIBERO-10 (30 eps/seed)
"""
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))
from pi05_probe import (
    Pi05ProbeEngine,
    _repeat_pi05_kv,
    make_att_2d_masks,
    prepare_attention_masks_4d,
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
    quat2axisangle,
)

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def select_tweedie_basin(cands: np.ndarray, curv: np.ndarray, replan_steps: int) -> Tuple[np.ndarray, int, float]:
    i_star = int(np.argmin(curv))
    flat = cands[:, :replan_steps, :].reshape(cands.shape[0], -1)
    d_star = np.linalg.norm(flat - flat[i_star : i_star + 1], axis=-1)
    diam = float(d_star.max())
    if diam < 1e-8:
        return cands[i_star].copy(), int(cands.shape[0]), 0.0
    in_b = d_star <= (0.5 * diam)
    in_b[i_star] = True
    c_sub = curv[in_b]
    c_scale = float(np.std(curv)) + 1e-6
    w = np.exp(np.clip(-(c_sub - float(c_sub.min())) / c_scale, -20.0, 0.0))
    w = w / (w.sum() + 1e-12)
    return np.tensordot(w, cands[in_b], axes=(0, 0)).astype(np.float32), int(in_b.sum()), diam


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
    replan_steps: int = 10,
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
        attention_mask=att4d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    g = torch.Generator(device=engine.device).manual_seed(rng_seed)
    noise_bank = torch.randn(
        (n_samples, engine.chunk_size, engine.max_action_dim),
        generator=g,
        device=engine.device,
        dtype=torch.float32,
    )
    dt = -1.0 / engine.num_steps
    diag: Dict[str, float] = {}

    if method == "vanilla" or n_samples == 1:
        x = noise_bank[:1].clone()
        for step in range(engine.num_steps):
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
            x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_tensor)
        chunk = engine._unnormalize_batch(x)[0]
        torch.cuda.synchronize()
        return chunk.copy(), (time.perf_counter() - t0) * 1000.0, diag

    if method == "euler_1step":
        x1 = noise_bank[:1].clone()
        t1 = torch.full((1,), 1.0, dtype=torch.float32, device=engine.device)
        v1 = model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x1, timestep=t1)
        x0_hat = x1 - v1
        chunk = engine._unnormalize_batch(x0_hat)[0]
        torch.cuda.synchronize()
        return chunk.copy(), (time.perf_counter() - t0) * 1000.0, diag

    # Sub-batch <= 8 for VRAM headroom on L40S 48GB even when N=16/32 and co-running SmolVLA!
    max_bs = 8
    cands_list = []
    curv_list = []
    for b0 in range(0, n_samples, max_bs):
        b1 = min(n_samples, b0 + max_bs)
        nb = b1 - b0
        kv_n = _repeat_pi05_kv(pkv_1, nb)
        pad_n = prefix_pad_masks.repeat(nb, 1)
        x_n = noise_bank[b0:b1].clone()
        x0_1step = None
        for step in range(engine.num_steps):
            t_tensor = torch.full((nb,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
            v_t = model.denoise_step(prefix_pad_masks=pad_n, past_key_values=kv_n, x_t=x_n, timestep=t_tensor)
            if step == 0:
                x0_1step = x_n - v_t
            x_n = x_n + dt * v_t
        curv_b = torch.linalg.norm((x0_1step - x_n)[:, :replan_steps, :engine.action_dim].reshape(nb, -1), dim=-1).cpu().numpy()
        curv_list.append(curv_b)
        cands_list.append(engine._unnormalize_batch(x_n))

    cands = np.concatenate(cands_list, axis=0)
    curv = np.concatenate(curv_list, axis=0)
    diag["curv_min"] = float(curv.min())
    diag["curv_max"] = float(curv.max())
    diag["curv_mean"] = float(curv.mean())

    if method == "tweedie_proj":
        chunk = cands[int(np.argmin(curv))]
    elif method == "tweedie_max":
        chunk = cands[int(np.argmax(curv))]
    elif method == "tweedie_basin":
        chunk, bsize, diam = select_tweedie_basin(cands, curv, replan_steps)
        diag["basin_size"] = float(bsize)
        diag["action_diam"] = diam
    elif method == "mean_bon":
        chunk = cands.mean(axis=0).astype(np.float32)
    elif method == "medoid_bon":
        w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        flat = (cands[:, :replan_steps, :] * w[None, None, :]).reshape(n_samples, -1)
        dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).mean(axis=1)
        chunk = cands[int(np.argmin(dists))]
    elif method == "bid_coh":
        if prev_tail is None:
            chunk = cands[int(np.argmin(curv))]
        else:
            L = min(len(prev_tail), replan_steps)
            coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
            chunk = cands[int(np.argmin(coh))]
    else:
        raise ValueError(method)

    torch.cuda.synchronize()
    return chunk.copy(), (time.perf_counter() - t0) * 1000.0, diag


def eval_one(
    engine: Pi05ProbeEngine,
    suite_name: str,
    method: str,
    n_samples: int,
    n_trials: int,
    seed: int,
    replan_steps: int = 10,
) -> Dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = SUITE_MAX_STEPS[suite_name]
    t0 = time.time()
    succ = 0
    eps = []
    lats = []
    curv_mins = []
    curv_maxs = []
    basin_sizes = []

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
                q = []
                ci = 0
                prev_tail = None
                done = False
                ep_cmin = []
                for t in range(max_steps):
                    if not q:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        img180 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                        wrist180 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                        chunk, ms, diag = pi05_flow_tts_infer(
                            engine, img180, wrist180, s, str(task.language),
                            rng_seed=ep_seed * 100 + ci,
                            method=method, n_samples=n_samples,
                            prev_tail=prev_tail, replan_steps=replan_steps,
                        )
                        lats.append(ms)
                        if "curv_min" in diag:
                            curv_mins.append(diag["curv_min"])
                            curv_maxs.append(diag["curv_max"])
                            ep_cmin.append(diag["curv_min"])
                        if "basin_size" in diag:
                            basin_sizes.append(diag["basin_size"])
                        prev_tail = chunk[replan_steps : 2 * replan_steps].copy()
                        q = list(chunk[:replan_steps])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
                succ += int(done)
                ep_rec = {"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1}
                if ep_cmin:
                    ep_rec["ep_curv_min"] = round(float(np.mean(ep_cmin)), 5)
                eps.append(ep_rec)
        finally:
            env.close()

    sr = round(100.0 * succ / max(len(eps), 1), 2)
    rec = {
        "suite": suite_name,
        "method": method,
        "n_samples": n_samples,
        "seed": seed,
        "sr_pct": sr,
        "succ": succ,
        "n": len(eps),
        "mean_ms": round(float(np.mean(lats)), 1),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }
    if curv_mins:
        rec["mean_curv_min"] = round(float(np.mean(curv_mins)), 5)
        rec["mean_curv_max"] = round(float(np.mean(curv_maxs)), 5)
    if basin_sizes:
        rec["mean_basin_size"] = round(float(np.mean(basin_sizes)), 2)
    return rec


def load_or_init(path: str, meta: Dict) -> Dict:
    if os.path.exists(path):
        return json.load(open(path))
    return {**meta, "runs": {}}


def save_atomic(path: str, obj: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== L40S PI0.5 (3.3B) FLOW-TTS SEAL SUITE START | GPU={gpu_name} | FP32 ===", flush=True)
    engine = Pi05ProbeEngine(
        model_path=os.path.join(ROOT, "models/pi05_libero_base"),
        tokenizer_path=os.path.join(ROOT, "models/paligemma_tokenizer/tokenizer.model"),
        device="cuda",
    )

    # =========================================================================
    # BLOCK A: Pi0.5 4/4 All-LIBERO Main Table (30 paired eps/suite, seed=7)
    # Start with LIBERO-10 missing ablations (tweedie_max, tweedie_basin, euler_1step) first!
    # =========================================================================
    fa = os.path.join(OUT_DIR, "l40s_pi05_blockA_4suites.json")
    da = load_or_init(fa, {"gpu": gpu_name, "backbone": "pi05_libero_base", "seed": 7, "n_trials": 3, "n_samples": 8})
    print("\n================ BLOCK A: PI0.5 4/4 ALL-LIBERO MAIN TABLE ================", flush=True)
    block_a_plan = [
        ("libero_10", ["tweedie_max", "tweedie_basin", "euler_1step", "tweedie_proj", "vanilla", "medoid_bon", "mean_bon", "bid_coh"]),
        ("libero_spatial", ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "euler_1step", "medoid_bon", "mean_bon", "bid_coh"]),
        ("libero_goal", ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "euler_1step", "medoid_bon", "mean_bon", "bid_coh"]),
        ("libero_object", ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "euler_1step", "medoid_bon", "mean_bon", "bid_coh"]),
    ]
    for suite, methods in block_a_plan:
        for m in methods:
            key = f"{suite}__{m}"
            if key in da["runs"]:
                continue
            rec = eval_one(engine, suite, m, n_samples=8, n_trials=3, seed=7)
            da["runs"][key] = rec
            save_atomic(fa, da)
            print(
                f"[PI05-A {suite:14s} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                flush=True,
            )

    # =========================================================================
    # BLOCK B: Pi0.5 Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-10
    # =========================================================================
    fb = os.path.join(OUT_DIR, "l40s_pi05_blockB_n_scaling.json")
    db = load_or_init(fb, {"gpu": gpu_name, "backbone": "pi05_libero_base", "suite": "libero_10", "seed": 7, "n_trials": 3})
    print("\n================ BLOCK B: PI0.5 N-SCALING (LIBERO-10, N=1..32) ================", flush=True)
    for N in [2, 4, 16, 32]:
        for m in ["tweedie_proj", "tweedie_max", "medoid_bon", "mean_bon"]:
            key = f"N{N}__{m}"
            if key in db["runs"]:
                continue
            rec = eval_one(engine, "libero_10", m, n_samples=N, n_trials=3, seed=7)
            db["runs"][key] = rec
            save_atomic(fb, db)
            print(
                f"[PI05-B N={N:2d} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                flush=True,
            )

    # =========================================================================
    # BLOCK C: Pi0.5 3-Seed Stability on LIBERO-10 (seeds=42, 123)
    # =========================================================================
    fc = os.path.join(OUT_DIR, "l40s_pi05_blockC_multiseed.json")
    dc = load_or_init(fc, {"gpu": gpu_name, "backbone": "pi05_libero_base", "suite": "libero_10", "n_trials": 3, "n_samples": 8})
    print("\n================ BLOCK C: PI0.5 3-SEED STABILITY (LIBERO-10) ================", flush=True)
    for seed in [42, 123]:
        for m in ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "medoid_bon", "mean_bon", "bid_coh"]:
            key = f"s{seed}__{m}"
            if key in dc["runs"]:
                continue
            rec = eval_one(engine, "libero_10", m, n_samples=8, n_trials=3, seed=seed)
            dc["runs"][key] = rec
            save_atomic(fc, dc)
            print(
                f"[PI05-C s={seed:3d} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                flush=True,
            )

    print("=== L40S PI0.5 FULL SEAL SUITE COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
