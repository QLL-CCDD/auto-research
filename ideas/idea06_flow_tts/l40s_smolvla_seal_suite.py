#!/usr/bin/env python3
"""
Idea 6 Flow-TTS (Tweedie-Proj) L40S 48GB Full Seal Suite — SmolVLA (0.45B).
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared Prefix KV-Cache.
Designed to co-run concurrently on L40S 48GB alongside Pi0.5 (~4.5 GB + ~18.5 GB = 23 GB / 46 GB)
to keep L40S GPU compute utilization saturated at ~95-100%!

Runs 3 sequential publication-grade blocks with incremental JSON checkpointing (auto-resume safe):
  Block A: 4/4 All-LIBERO High-Power 40-ep Main Table (160 paired CRN eps x 8 methods = 1,280 eps)
           vanilla, tweedie_proj, tweedie_basin, tweedie_max, euler_1step, medoid_bon, mean_bon, bid_coh
  Block B: Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-10 + LIBERO-Spatial (30 eps/suite)
  Block C: 3-Seed Stability (seeds=42, 123) across all 4 suites (20 eps/suite/seed)
"""
import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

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


def _expand_pkv(pkv, n: int):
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


class SmolVLASealEngine:
    def __init__(self, device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors

        self.make_att_2d_masks = make_att_2d_masks
        mpath = os.path.join(ROOT, "models/smolvla_libero")
        t0 = time.time()
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(mpath).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=mpath)
        self.model = self.policy.model
        self.cfg = self.policy.config
        self.act_dim = int(self.cfg.output_features["action"].shape[0])
        self.num_steps = int(self.cfg.num_steps)
        print(f"[SmolVLA-L40S] Loaded FP32 in {time.time()-t0:.2f}s (K={self.num_steps})", flush=True)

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
        replan_steps: int = 10,
    ) -> Tuple[np.ndarray, float, Dict[str, float]]:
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
        noise_bank = torch.randn(
            (n_samples, self.cfg.chunk_size, self.cfg.max_action_dim),
            generator=g, device=self.device, dtype=torch.float32,
        )
        dt = -1.0 / self.num_steps
        diag: Dict[str, float] = {}

        if method == "vanilla" or n_samples == 1:
            x = noise_bank[:1].clone()
            for s in range(self.num_steps):
                t_val = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            torch.cuda.synchronize()
            return chunk, (time.perf_counter() - t0) * 1000.0, diag

        if method == "euler_1step":
            x1 = noise_bank[:1].clone()
            t1 = torch.full((1,), 1.0, dtype=torch.float32, device=self.device)
            v1 = self.model.denoise_step(pp, pkv_1, x1, t1)
            x0_hat = x1 - v1
            chunk = self.post(x0_hat[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            torch.cuda.synchronize()
            return chunk, (time.perf_counter() - t0) * 1000.0, diag

        max_bs = 16
        cands_list = []
        curv_list = []
        for b0 in range(0, n_samples, max_bs):
            b1 = min(n_samples, b0 + max_bs)
            nb = b1 - b0
            pp_n = pp.expand(nb, -1)
            pkv_n = _expand_pkv(pkv_1, nb)
            x_n = noise_bank[b0:b1].clone()
            x0_1step = None
            for s in range(self.num_steps):
                t_val = torch.full((nb,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                v = self.model.denoise_step(pp_n, pkv_n, x_n, t_val)
                if s == 0:
                    x0_1step = x_n - v
                x_n = x_n + dt * v
            curv_b = torch.linalg.norm((x0_1step - x_n)[:, :replan_steps, :self.act_dim].reshape(nb, -1), dim=-1).cpu().numpy()
            curv_list.append(curv_b)
            for i in range(nb):
                cands_list.append(self.post(x_n[i, :, :self.act_dim]).cpu().numpy().astype(np.float32))

        cands = np.stack(cands_list, axis=0)
        curv = np.concatenate(curv_list, axis=0)
        diag["curv_min"] = float(curv.min())
        diag["curv_max"] = float(curv.max())
        diag["curv_mean"] = float(curv.mean())

        if method == "tweedie_proj":
            chunk = cands[int(np.argmin(curv))].copy()
        elif method == "tweedie_max":
            chunk = cands[int(np.argmax(curv))].copy()
        elif method == "tweedie_basin":
            chunk, bsize, diam = select_tweedie_basin(cands, curv, replan_steps)
            diag["basin_size"] = float(bsize)
            diag["action_diam"] = diam
        elif method == "mean_bon":
            chunk = cands.mean(axis=0).astype(np.float32)
        elif method == "medoid_bon":
            flat = cands[:, :replan_steps, :].reshape(n_samples, -1)
            dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).sum(axis=1)
            chunk = cands[int(np.argmin(dists))].copy()
        elif method == "bid_coh":
            if prev_tail is None:
                chunk = cands[int(np.argmin(curv))].copy()
            else:
                L = min(len(prev_tail), replan_steps)
                coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
                chunk = cands[int(np.argmin(coh))].copy()
        else:
            raise ValueError(method)

        torch.cuda.synchronize()
        return chunk, (time.perf_counter() - t0) * 1000.0, diag


def eval_one(
    engine: SmolVLASealEngine,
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
                        chunk, ms, diag = engine.infer(
                            obs["agentview_image"], obs["robot0_eye_in_hand_image"], s, str(task.language),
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
    print(f"=== L40S SMOLVLA (0.45B) FLOW-TTS SEAL SUITE START | GPU={gpu_name} | FP32 ===", flush=True)
    engine = SmolVLASealEngine(device="cuda")

    # =========================================================================
    # BLOCK A: 4/4 High-Power 40-ep Main Table (seed=7, n_trials=4 -> 160 paired eps)
    # =========================================================================
    fa = os.path.join(OUT_DIR, "l40s_smolvla_blockA_40ep_4suites.json")
    da = load_or_init(fa, {"gpu": gpu_name, "backbone": "smolvla_libero", "seed": 7, "n_trials": 4, "n_samples": 8})
    print("\n================ BLOCK A: SMOLVLA 4/4 40-EP MAIN TABLE ================", flush=True)
    methods_a = ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "euler_1step", "medoid_bon", "mean_bon", "bid_coh"]
    for suite in ["libero_10", "libero_spatial", "libero_goal", "libero_object"]:
        for m in methods_a:
            key = f"{suite}__{m}"
            if key in da["runs"]:
                continue
            rec = eval_one(engine, suite, m, n_samples=8, n_trials=4, seed=7)
            da["runs"][key] = rec
            save_atomic(fa, da)
            print(
                f"[SMOL-A 40ep {suite:14s} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                flush=True,
            )

    # =========================================================================
    # BLOCK B: N-Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-10 + Spatial (30 eps)
    # =========================================================================
    fb = os.path.join(OUT_DIR, "l40s_smolvla_blockB_n_scaling.json")
    db = load_or_init(fb, {"gpu": gpu_name, "backbone": "smolvla_libero", "seed": 7, "n_trials": 3})
    print("\n================ BLOCK B: SMOLVLA N-SCALING (N=1..32) ================", flush=True)
    for suite in ["libero_10", "libero_spatial"]:
        for N in [1, 2, 4, 8, 16, 32]:
            ms = ["vanilla"] if N == 1 else ["tweedie_proj", "tweedie_basin", "tweedie_max", "medoid_bon", "mean_bon"]
            for m in ms:
                key = f"{suite}__N{N}__{m}"
                if key in db["runs"]:
                    continue
                rec = eval_one(engine, suite, m, n_samples=N, n_trials=3, seed=7)
                db["runs"][key] = rec
                save_atomic(fb, db)
                print(
                    f"[SMOL-B {suite:14s} N={N:2d} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                    f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                    flush=True,
                )

    # =========================================================================
    # BLOCK C: 3-Seed Stability (seeds=42, 123) across all 4 suites (20 eps/suite/seed)
    # =========================================================================
    fc = os.path.join(OUT_DIR, "l40s_smolvla_blockC_multiseed.json")
    dc = load_or_init(fc, {"gpu": gpu_name, "backbone": "smolvla_libero", "n_trials": 2, "n_samples": 8})
    print("\n================ BLOCK C: SMOLVLA 3-SEED STABILITY ================", flush=True)
    for seed in [42, 123]:
        for suite in ["libero_10", "libero_spatial", "libero_goal", "libero_object"]:
            for m in ["vanilla", "tweedie_proj", "tweedie_basin", "tweedie_max", "medoid_bon", "mean_bon", "bid_coh"]:
                key = f"s{seed}__{suite}__{m}"
                if key in dc["runs"]:
                    continue
                rec = eval_one(engine, suite, m, n_samples=8, n_trials=2, seed=seed)
                dc["runs"][key] = rec
                save_atomic(fc, dc)
                print(
                    f"[SMOL-C s={seed:3d} {suite:14s} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                    f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s",
                    flush=True,
                )

    print("=== L40S SMOLVLA FULL SEAL SUITE COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
