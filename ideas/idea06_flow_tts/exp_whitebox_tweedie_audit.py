#!/usr/bin/env python3
"""
White-Box Mechanistic Verification for "Zero Noise, One Step" (Idea 6):
Tests Theorems 1 & 2 directly on real LIBERO observations (4 suites x 16 states = 64 states)
for BOTH SmolVLA-v1 (0.45B) and Pi0.5 (3.3B) under strict FP32:
  1) Theorem 1 (Tweedie-Flow Posterior Mean & ODE Variance Injection):
     For K in {1, 2, 3, 5, 10, 20} (M=16 paired draws), measures action dispersion sigma_K,
     distance to 10-step MC posterior mean E[x_0|o], and action smoothness across chunk steps.
  2) Theorem 2 (Prior-Mode Approximation Error Minimization at x_1 = 0):
     Sweeps noise radius r in {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0} (in units of sqrt(D))
     and measures ||x0^(1)(r*u) - E[x0|o]||_2 & angular dispersion across 8 random unit vectors.
  3) Pure Isolated Wall-Clock Latency & Control Frequency (Hz) with zero concurrent contention.
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))

from l40s_kstep_tweedie_discovery import (
    Pi05KStepEngine,
    SmolVLAKStepEngine,
    _expand_pkv_smol,
    quat2axisangle,
)

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
K_LIST = [1, 2, 3, 5, 10, 20]
RADII = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def collect_real_states(engine, states_per_suite: int = 16, seed: int = 7) -> List[Dict]:
    """Collect real on-policy LIBERO states (init + mid-rollout) across all 4 suites."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    collected = []
    for suite_name in SUITES:
        bench = benchmark.get_benchmark_dict()[suite_name]()
        n_tasks = min(8, bench.n_tasks)
        per_task = max(1, states_per_suite // n_tasks)
        for tid in range(n_tasks):
            task = bench.get_task(tid)
            inits = bench.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            try:
                env.seed(seed * 1000 + tid)
                env.reset()
                obs = env.set_init_state(inits[0])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                # Snapshot 1: early state (step 0), Snapshot 2: mid-execution state (step 40)
                snap_steps = [0, 40][:per_task]
                q, ci = [], 0
                for t in range(max(snap_steps) + 1):
                    if t in snap_steps:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        collected.append({
                            "suite": suite_name,
                            "task_id": tid,
                            "step": t,
                            "agent_img": obs["agentview_image"].copy(),
                            "wrist_img": obs["robot0_eye_in_hand_image"].copy(),
                            "state_8d": s,
                            "task_str": str(task.language),
                        })
                    if t == max(snap_steps):
                        break
                    if not q:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        chunk, _ = engine.infer(
                            obs["agentview_image"], obs["robot0_eye_in_hand_image"], s,
                            str(task.language), rng_seed=seed * 10000 + tid * 100 + ci,
                            mode="kstep", k_steps=10,
                        )
                        q = list(chunk[:10])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
            finally:
                env.close()
    return collected


@torch.no_grad()
def encode_prefix(engine, backbone: str, st: Dict):
    i1 = np.ascontiguousarray(st["agent_img"][::-1, ::-1]).copy()
    i2 = np.ascontiguousarray(st["wrist_img"][::-1, ::-1]).copy()
    if backbone == "smolvla":
        raw = {
            "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(st["state_8d"].astype(np.float32)),
            "task": st["task_str"],
        }
        batch = engine.pre(raw)
        images, img_masks = engine.policy.prepare_images(batch)
        lt = batch["observation.language.tokens"]
        lm = batch["observation.language.attention_mask"]
        s = engine.policy.prepare_state(batch)
        pe, pp, pa = engine.model.embed_prefix(images, img_masks, lt, lm, s)
        att2d = engine.make_att_2d_masks(pp, pa)
        pos_ids = torch.cumsum(pp, dim=1) - 1
        _, pkv_1 = engine.model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=engine.cfg.use_cache,
        )
        return pp, pkv_1, (engine.cfg.chunk_size, engine.cfg.max_action_dim)
    else:
        eng = engine.engine
        model = eng.model
        batch = eng._obs_to_batch(i1, i2, st["state_8d"], st["task_str"])
        images, img_masks = eng.policy._preprocess_images(batch)
        pe, pp, pa = model.embed_prefix(images, img_masks, batch[engine.OBS_LANG], batch[engine.OBS_MASK])
        att2d = engine.make_att_2d_masks(pp, pa)
        pos_ids = torch.cumsum(pp, dim=1) - 1
        att4d = engine.prepare_attention_masks_4d(att2d)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv_1 = model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=True,
        )
        return pp, pkv_1, (eng.chunk_size, eng.max_action_dim)


@torch.no_grad()
def denoise_batch(engine, backbone: str, pp, pkv_1, x_init: torch.Tensor, k_steps: int) -> np.ndarray:
    n = x_init.shape[0]
    device = x_init.device
    dt = -1.0 / k_steps
    x = x_init.clone()
    if backbone == "smolvla":
        pp_n = pp.expand(n, -1)
        pkv_n = _expand_pkv_smol(pkv_1, n)
        for s in range(k_steps):
            t_val = torch.full((n,), 1.0 + s * dt, device=device, dtype=torch.float32)
            x = x + dt * engine.model.denoise_step(pp_n, pkv_n, x, t_val)
        return np.stack([engine.post(x[i, :, :engine.act_dim]).cpu().numpy().astype(np.float32) for i in range(n)], axis=0)
    else:
        eng = engine.engine
        pp_n = pp.repeat(n, 1)
        kv_n = engine._repeat_kv(pkv_1, n)
        for s in range(k_steps):
            t_val = torch.full((n,), 1.0 + s * dt, device=device, dtype=torch.float32)
            x = x + dt * eng.model.denoise_step(prefix_pad_masks=pp_n, past_key_values=kv_n, x_t=x, timestep=t_val)
        return eng._unnormalize_batch(x).astype(np.float32)


def run_audit(backbone: str, states_per_suite: int = 16, m_samples: int = 16):
    engine = SmolVLAKStepEngine("cuda") if backbone == "smolvla" else Pi05KStepEngine("cuda")
    device = engine.device
    print(f"[{backbone}] Collecting {states_per_suite * 4} real LIBERO states...", flush=True)
    states = collect_real_states(engine, states_per_suite=states_per_suite)
    print(f"[{backbone}] Collected {len(states)} states. Running Theorems 1 & 2 audit...", flush=True)

    # Metrics accumulators (evaluated on executed 10-step action chunk [:, :10, :7])
    k_disp = {k: [] for k in K_LIST}         # RMS dispersion across M draws
    k_bias_to_mc10 = {k: [] for k in K_LIST} # L2 dist of mean(x0^K) to MC mean(x0^10)
    k_rmse_to_mc10 = {k: [] for k in K_LIST} # Per-sample RMS dist to MC mean(x0^10)
    k1_zero_dist_mc10 = []
    k1_rand_dist_mc10 = []
    k1_zero_vs_k1_mean16 = []
    k1_vel_curv_proxy = []                   # ||v(0,1) - v(-0.5*v(0,1), 0.5)||_2
    radius_mse_mc10 = {r: [] for r in RADII}
    radius_disp = {r: [] for r in RADII}

    batch_sz = 8 if backbone == "pi05" else 16

    for idx, st in enumerate(states):
        pp, pkv_1, (c_len, a_dim) = encode_prefix(engine, backbone, st)
        g = torch.Generator(device=device).manual_seed(202600 + idx)
        x1_m = torch.randn((m_samples, c_len, a_dim), generator=g, device=device, dtype=torch.float32)

        # Denoise M samples in chunks of batch_sz for every K
        k_outs = {}
        for k in K_LIST:
            parts = []
            for b0 in range(0, m_samples, batch_sz):
                parts.append(denoise_batch(engine, backbone, pp, pkv_1, x1_m[b0:b0 + batch_sz], k))
            arr = np.concatenate(parts, axis=0)[:, :10, :7] # (M, 10, 7)
            k_outs[k] = arr

        # Zero-noise 1-step x1=0
        x0_zero_full = denoise_batch(
            engine, backbone, pp, pkv_1,
            torch.zeros((1, c_len, a_dim), device=device, dtype=torch.float32), 1
        )[0, :10, :7]
        x0_zero_2step = denoise_batch(
            engine, backbone, pp, pkv_1,
            torch.zeros((1, c_len, a_dim), device=device, dtype=torch.float32), 2
        )[0, :10, :7]

        mc10_mean = k_outs[10].mean(axis=0) # empirical E[x_0 | o]
        mc1_mean = k_outs[1].mean(axis=0)

        k1_zero_dist_mc10.append(float(np.linalg.norm(x0_zero_full - mc10_mean)))
        k1_rand_dist_mc10.append(float(np.mean(np.linalg.norm(k_outs[1] - mc10_mean[None], axis=(1, 2)))))
        k1_zero_vs_k1_mean16.append(float(np.linalg.norm(x0_zero_full - mc1_mean)))
        k1_vel_curv_proxy.append(float(np.linalg.norm(x0_zero_2step - x0_zero_full)))

        for k in K_LIST:
            arr = k_outs[k]
            mu_k = arr.mean(axis=0)
            disp = float(np.sqrt(np.mean(np.sum((arr - mu_k[None]) ** 2, axis=(1, 2)))))
            bias = float(np.linalg.norm(mu_k - mc10_mean))
            rmse = float(np.sqrt(np.mean(np.sum((arr - mc10_mean[None]) ** 2, axis=(1, 2)))))
            k_disp[k].append(disp)
            k_bias_to_mc10[k].append(bias)
            k_rmse_to_mc10[k].append(rmse)

        # Theorem 2: noise radius sweep (8 random unit directions normalized to sqrt(D))
        u_raw = torch.randn((8, c_len, a_dim), generator=g, device=device, dtype=torch.float32)
        d_total = float(c_len * a_dim)
        u_norm = u_raw / (u_raw.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8).view(8, 1, 1)) * math.sqrt(d_total)
        for r in RADII:
            if r == 0.0:
                radius_mse_mc10[r].append(float(np.linalg.norm(x0_zero_full - mc10_mean)))
                radius_disp[r].append(0.0)
            else:
                out_r = denoise_batch(engine, backbone, pp, pkv_1, u_norm * r, 1)[:, :10, :7]
                mu_r = out_r.mean(axis=0)
                radius_mse_mc10[r].append(float(np.mean(np.linalg.norm(out_r - mc10_mean[None], axis=(1, 2)))))
                radius_disp[r].append(float(np.sqrt(np.mean(np.sum((out_r - mu_r[None]) ** 2, axis=(1, 2))))))

    # Part 3: Pure isolated wall-clock latency (10 warmup + 40 timed calls on states[0])
    print(f"[{backbone}] Running isolated wall-clock latency benchmark...", flush=True)
    st0 = states[0]
    lat_bench = {}
    for name, mode, k in [
        ("K1_zero", "euler_1step_zero", 1),
        ("K1_rand", "kstep", 1),
        ("K1_mean8", "euler_1step_mean8", 1),
        ("K2_zero", "euler_2step_zero", 2),
        ("K2_rand", "kstep", 2),
        ("K3_rand", "kstep", 3),
        ("K5_rand", "kstep", 5),
        ("K10_rand", "kstep", 10),
        ("K20_rand", "kstep", 20),
    ]:
        for w in range(5):
            engine.infer(st0["agent_img"], st0["wrist_img"], st0["state_8d"], st0["task_str"], 999 + w, mode, k)
        ts = []
        for it in range(30):
            _, ms = engine.infer(st0["agent_img"], st0["wrist_img"], st0["state_8d"], st0["task_str"], 2000 + it, mode, k)
            ts.append(ms)
        med = float(np.median(ts))
        lat_bench[name] = {
            "mean_ms": round(float(np.mean(ts)), 2),
            "median_ms": round(med, 2),
            "p95_ms": round(float(np.percentile(ts, 95)), 2),
            "chunk_hz": round(1000.0 / med, 2),
            "action_hz_replan10": round(10000.0 / med, 1),
        }

    result = {
        "backbone": backbone,
        "num_states": len(states),
        "m_samples": m_samples,
        "theorem1_k_curve": {
            str(k): {
                "dispersion_rms": round(float(np.mean(k_disp[k])), 5),
                "bias_to_mc10_l2": round(float(np.mean(k_bias_to_mc10[k])), 5),
                "sample_rmse_to_mc10": round(float(np.mean(k_rmse_to_mc10[k])), 5),
            }
            for k in K_LIST
        },
        "theorem1_summary": {
            "k1_zero_to_mc10_l2": round(float(np.mean(k1_zero_dist_mc10)), 5),
            "k1_rand_to_mc10_l2": round(float(np.mean(k1_rand_dist_mc10)), 5),
            "k1_zero_to_k1_mean16_l2": round(float(np.mean(k1_zero_vs_k1_mean16)), 5),
            "k1_zero_to_k2_zero_curv_l2": round(float(np.mean(k1_vel_curv_proxy)), 5),
            "variance_ratio_k10_over_k1": round(float(np.mean(k_disp[10]) / max(np.mean(k_disp[1]), 1e-9)), 2),
        },
        "theorem2_radius_sweep": {
            str(r): {
                "dist_to_mc10_l2": round(float(np.mean(radius_mse_mc10[r])), 5),
                "dispersion_rms": round(float(np.mean(radius_disp[r])), 5),
            }
            for r in RADII
        },
        "isolated_latency": lat_bench,
    }
    out_path = os.path.join(OUT_DIR, f"l40s_whitebox_tweedie_{backbone}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"SAVED {out_path}", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    import math
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["smolvla", "pi05"], required=True)
    ap.add_argument("--states_per_suite", type=int, default=16)
    ap.add_argument("--m_samples", type=int, default=16)
    args = ap.parse_args()
    run_audit(args.backbone, args.states_per_suite, args.m_samples)
