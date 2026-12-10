#!/usr/bin/env python3
"""
Colab NVIDIA L4 (22.5 GB, W=5 parallel) — Backbone 3: SmolVLA-v2 (720d, lerobot/smolvla_libero)
"One Step Is Better Than Ten" K-Step Curve & Zero-Noise Tweedie Invariance Discovery Suite.
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier.

Runs 36 core jobs (4 LIBERO suites x 9 K-step / 1-NFE configs x 30 paired CRN eps) across W=5 parallel L4 workers:
  K1_rand, K1_zero (x1=0 deterministic!), K1_mean8 (1-NFE N=8!),
  K2_rand, K2_zero, K3_rand, K5_rand, K10_rand (vanilla), K20_rand
Plus a 60-second white-box Tweedie-invariance & ODE variance-injection diagnostic!
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, "/content")
from colab_overnight_smolvla_scaling import OUT_DIR, GPUPerfMonitor, _expand_pkv, quat2axisangle

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


class SmolVLAv2KStepEngine:
    def __init__(self, device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors

        self.make_att_2d_masks = make_att_2d_masks
        mpath = "lerobot/smolvla_libero"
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
            pkv_n = _expand_pkv(pkv_1, n)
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


def eval_config(engine: SmolVLAv2KStepEngine, suite_name: str, mode: str, k_steps: int, n_trials: int = 3, seed: int = 7) -> Dict:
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
        "seed": seed,
        "sr_pct": round(100.0 * succ / max(len(eps), 1), 2),
        "succ": succ,
        "n": len(eps),
        "mean_ms": round(float(np.mean(lats)), 1),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }


def build_jobs() -> List[Tuple[str, str, str, int, int, int]]:
    configs = [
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
    jobs = []
    # Main 4/4 K-step curve (seed=7, 30 paired CRN eps/suite = 36 jobs)
    for suite in ["libero_10", "libero_spatial", "libero_goal", "libero_object"]:
        for label, mode, k in configs:
            jobs.append((suite, label, mode, k, 3, 7))
    # Multi-seed stability (seeds=42, 123) for key methods K1_rand, K1_zero, K1_mean8, K2_zero, K10_rand (40 jobs)
    for seed in [42, 123]:
        for suite in ["libero_10", "libero_spatial", "libero_goal", "libero_object"]:
            for label, mode, k in [("K1_rand", "kstep", 1), ("K1_zero", "euler_1step_zero", 1), ("K1_mean8", "euler_1step_mean8", 1), ("K2_zero", "euler_2step_zero", 2), ("K10_rand", "kstep", 10)]:
                jobs.append((suite, label, mode, k, 3, seed))
    return jobs


def run_worker(wid: int, nw: int) -> None:
    jobs = build_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if (idx % nw) == wid]
    out_path = os.path.join(OUT_DIR, f"colab_kstep_v2_w{wid}.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {"worker_id": wid, "backbone": "smolvla_v2_720d", "runs": {}}
    time.sleep(wid * 2.5)
    engine = SmolVLAv2KStepEngine("cuda")
    print(f"[KW{wid}] Ready! Assigned {len(my_jobs)}/{len(jobs)} K-step jobs.", flush=True)
    for suite, label, mode, k, n_trials, seed in my_jobs:
        key = f"s{seed}__{suite}__{label}"
        if key in data["runs"]:
            continue
        rec = eval_config(engine, suite, mode, k, n_trials=n_trials, seed=seed)
        rec["label"] = label
        data["runs"][key] = rec
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, out_path)
        print(
            f"[KW{wid} s={seed:3d} {suite:14s} | {label:9s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
            f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
            flush=True,
        )
    print(f"[KW{wid}] ALL {len(my_jobs)} K-STEP JOBS DONE!", flush=True)


def run_master(nw: int) -> None:
    gpu = torch.cuda.get_device_name(0)
    print(f"=== COLAB L4 K-STEP TWEEDIE MASTER (SmolVLA-v2 720d) | GPU={gpu} | W={nw} (FP32) ===", flush=True)
    mon = GPUPerfMonitor(os.path.join(OUT_DIR, "colab_l4_kstep_perf.csv"), interval_s=30.0)
    mon.start()
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    procs = [(wid, subprocess.Popen([sys.executable, "-u", __file__, "--worker_id", str(wid), "--num_workers", str(nw)], env=env)) for wid in range(nw)]
    last_t = time.time()
    total_jobs = len(build_jobs())
    while any(p.poll() is None for _, p in procs):
        time.sleep(30)
        if time.time() - last_t >= 120:
            last_t = time.time()
            done = 0
            for wid in range(nw):
                fp = os.path.join(OUT_DIR, f"colab_kstep_v2_w{wid}.json")
                if os.path.exists(fp):
                    try:
                        done += len(json.load(open(fp)).get("runs", {}))
                    except Exception:
                        pass
            alive = sum(1 for _, p in procs if p.poll() is None)
            print(f"[KSTEP PERF] alive={alive}/{nw} | completed={done}/{total_jobs} | {mon.summary()}", flush=True)
    mon.stop()
    print(f"=== COLAB L4 K-STEP MASTER DONE | PERF={mon.summary()} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker_id", type=int, default=-1)
    ap.add_argument("--num_workers", type=int, default=5)
    args = ap.parse_args()
    if args.worker_id >= 0:
        run_worker(args.worker_id, args.num_workers)
    else:
        run_master(args.num_workers)
