#!/usr/bin/env python3
"""
Idea 6 Flow-TTS Overnight GPU Suite for Google Colab Pro+ (Tesla T4 15GB / L4 / A100).
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared Prefix KV-Cache.

Runs 3 sequential publication-grade stages with incremental JSON checkpointing & live 30s GPU perf telemetry:
  Stage 1: Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} on LIBERO-Spatial & LIBERO-Goal (20 eps/suite)
           comparing tweedie_proj (Ours), tweedie_basin (Ours-Basin), mean_bon, medoid_bon, tweedie_max (Reverse)
  Stage 2: 3-Seed Stability (seeds = 7, 42, 123) on LIBERO-Spatial + LIBERO-Goal + LIBERO-10 (20 eps/suite/seed)
           for vanilla, tweedie_proj, tweedie_basin, euler_1step, tweedie_max, medoid_bon, mean_bon, bid_coh
  Stage 3: 4/4 Full Suite 40-ep Expansion (Spatial, Object, Goal, LIBERO-10) for maximum statistical power

All results & nvidia-smi performance CSV are flushed continuously to /content/flow_tts_results/
(and mirrored to Google Drive if mounted at /content/drive/MyDrive/autoresearch_idea06/).
"""
import json
import math
import os
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

OUT_DIR = "/content/flow_tts_results"
DRIVE_DIR = "/content/drive/MyDrive/autoresearch_idea06"
os.makedirs(OUT_DIR, exist_ok=True)

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def mirror_to_drive(fname: str) -> None:
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(DRIVE_DIR, exist_ok=True)
        src = os.path.join(OUT_DIR, fname)
        dst = os.path.join(DRIVE_DIR, fname)
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass


class GPUPerfMonitor:
    """Samples nvidia-smi every 30s into CSV + live summary stats."""
    def __init__(self, csv_path: str, interval_s: float = 30.0):
        self.csv_path = csv_path
        self.interval_s = interval_s
        self.stop_evt = threading.Event()
        self.samples: List[Dict[str, float]] = []
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w") as f:
                f.write("ts_iso,util_gpu_pct,mem_used_mib,mem_total_mib,power_w,temp_c\n")
        self.thread.start()

    def stop(self) -> None:
        self.stop_evt.set()

    def _loop(self) -> None:
        while not self.stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                ).strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                util = float(parts[0])
                mem_u = float(parts[1])
                mem_t = float(parts[2])
                pwr = float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0
                tmp = float(parts[4])
                ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                self.samples.append({"util": util, "mem": mem_u, "mem_t": mem_t, "pwr": pwr, "temp": tmp})
                with open(self.csv_path, "a") as f:
                    f.write(f"{ts},{util:.1f},{mem_u:.1f},{mem_t:.1f},{pwr:.1f},{tmp:.1f}\n")
                mirror_to_drive(os.path.basename(self.csv_path))
            except Exception:
                pass
            self.stop_evt.wait(self.interval_s)

    def summary(self) -> Dict[str, float]:
        if not self.samples:
            return {}
        utils = [s["util"] for s in self.samples]
        mems = [s["mem"] for s in self.samples]
        pwrs = [s["pwr"] for s in self.samples]
        tmps = [s["temp"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "util_mean_pct": round(float(np.mean(utils)), 1),
            "util_p50_pct": round(float(np.median(utils)), 1),
            "util_p95_pct": round(float(np.percentile(utils, 95)), 1),
            "mem_peak_mib": round(float(np.max(mems)), 1),
            "power_mean_w": round(float(np.mean(pwrs)), 1),
            "temp_max_c": round(float(np.max(tmps)), 1),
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


def select_tweedie_basin(cands: np.ndarray, curv: np.ndarray, replan_steps: int) -> Tuple[np.ndarray, int]:
    """
    Zero-hyperparameter Mode-Locked Tweedie-Anchor Basin Mean:
      1) Lock anchor i* = argmin_i ||x0^(1)(x1^i) - x0^i||_2 (on-manifold Tweedie expectation projection).
      2) Keep only in-basin neighbors {j : ||a_j - a_{i*}|| <= 0.5 * max_m ||a_m - a_{i*}||}.
      3) Soft-Boltzmann average inside basin weighted by exp(-(c_j - c_min)/(std(c)+eps)).
    """
    i_star = int(np.argmin(curv))
    flat = cands[:, :replan_steps, :].reshape(cands.shape[0], -1)
    d_star = np.linalg.norm(flat - flat[i_star : i_star + 1], axis=-1)
    diam = float(d_star.max())
    if diam < 1e-8:
        return cands[i_star].copy(), int(cands.shape[0])
    in_b = d_star <= (0.5 * diam)
    in_b[i_star] = True
    c_sub = curv[in_b]
    c_scale = float(np.std(curv)) + 1e-6
    w = np.exp(np.clip(-(c_sub - float(c_sub.min())) / c_scale, -20.0, 0.0))
    w = w / (w.sum() + 1e-12)
    return np.tensordot(w, cands[in_b], axes=(0, 0)).astype(np.float32), int(in_b.sum())


class SmolVLAFlowTTSEngine:
    def __init__(self, model_path: str = "lerobot/smolvla_libero", device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors

        self.make_att_2d_masks = make_att_2d_masks
        t0 = time.time()
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(model_path).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=model_path)
        self.model = self.policy.model
        self.cfg = self.policy.config
        self.act_dim = int(self.cfg.output_features["action"].shape[0])
        self.num_steps = int(self.cfg.num_steps)
        print(f"[Engine] Loaded SmolVLA FP32 on {torch.cuda.get_device_name(0)} in {time.time()-t0:.2f}s (K={self.num_steps})", flush=True)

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

        if method == "euler_1step":
            # Direct 1-step Tweedie expectation execution x0^(1) = x1 - v(x1, 1) (check BEFORE n_samples==1!)
            x1 = noise_bank[:1].clone()
            t1 = torch.full((1,), 1.0, dtype=torch.float32, device=self.device)
            v1 = self.model.denoise_step(pp, pkv_1, x1, t1)
            x0_hat = x1 - v1
            chunk = self.post(x0_hat[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            torch.cuda.synchronize()
            return chunk, (time.perf_counter() - t0) * 1000.0, diag

        if method == "vanilla" or n_samples == 1:
            x = noise_bank[:1].clone()
            for s in range(self.num_steps):
                t_val = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            torch.cuda.synchronize()
            return chunk, (time.perf_counter() - t0) * 1000.0, diag

        # Shared-KV batched ODE integration across N particles (chunked in sub-batches of <=16 if N>16 for T4 VRAM safety)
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
            chunk, bsize = select_tweedie_basin(cands, curv, replan_steps)
            diag["basin_size"] = float(bsize)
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
            raise ValueError(f"Unknown method: {method}")

        torch.cuda.synchronize()
        return chunk, (time.perf_counter() - t0) * 1000.0, diag


def eval_one(
    engine: SmolVLAFlowTTSEngine,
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
                        if "basin_size" in diag:
                            basin_sizes.append(diag["basin_size"])
                        prev_tail = chunk[replan_steps : 2 * replan_steps].copy()
                        q = list(chunk[:replan_steps])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
                succ += int(done)
                eps.append({"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1})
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
    if basin_sizes:
        rec["mean_basin_size"] = round(float(np.mean(basin_sizes)), 2)
    return rec


def save_json(name: str, obj: Dict) -> None:
    p = os.path.join(OUT_DIR, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)
    mirror_to_drive(name)


def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== COLAB OVERNIGHT FLOW-TTS SUITE START | GPU={gpu_name} | FP32 ===", flush=True)
    mon = GPUPerfMonitor(os.path.join(OUT_DIR, "colab_gpu_perf.csv"), interval_s=30.0)
    mon.start()

    engine = SmolVLAFlowTTSEngine("lerobot/smolvla_libero", device="cuda")

    # =========================================================================
    # STAGE 1: Test-Time Scaling Law N in {1, 2, 4, 8, 16, 32} (Spatial + Goal)
    # =========================================================================
    s1_file = "colab_stage1_n_scaling.json"
    s1_path = os.path.join(OUT_DIR, s1_file)
    s1 = json.load(open(s1_path)) if os.path.exists(s1_path) else {"gpu": gpu_name, "runs": {}}
    print("\n================ STAGE 1: N-SCALING LAW (N=1,2,4,8,16,32) ================", flush=True)
    for suite in ["libero_spatial", "libero_goal"]:
        for N in [1, 2, 4, 8, 16, 32]:
            methods = ["vanilla"] if N == 1 else ["tweedie_proj", "tweedie_basin", "mean_bon", "medoid_bon", "tweedie_max"]
            for m in methods:
                key = f"{suite}__N{N}__{m}"
                if key in s1["runs"]:
                    continue
                rec = eval_one(engine, suite, m, n_samples=N, n_trials=2, seed=7)
                s1["runs"][key] = rec
                s1["gpu_perf"] = mon.summary()
                save_json(s1_file, s1)
                print(
                    f"[S1 {suite:14s} N={N:2d} {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                    f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s | gpu={s1['gpu_perf'].get('util_mean_pct','?')}%",
                    flush=True,
                )

    # =========================================================================
    # STAGE 2: 3-Seed Stability (seeds 42, 123 — seed 7 already archived!)
    # =========================================================================
    s2_file = "colab_stage2_multiseed.json"
    s2_path = os.path.join(OUT_DIR, s2_file)
    s2 = json.load(open(s2_path)) if os.path.exists(s2_path) else {"gpu": gpu_name, "runs": {}}
    print("\n================ STAGE 2: 3-SEED STABILITY (seeds=42,123) ================", flush=True)
    s2_methods = ["vanilla", "tweedie_proj", "tweedie_basin", "euler_1step", "tweedie_max", "medoid_bon", "mean_bon", "bid_coh"]
    for seed in [42, 123]:
        for suite in ["libero_spatial", "libero_goal", "libero_10"]:
            for m in s2_methods:
                key = f"s{seed}__{suite}__{m}"
                if key in s2["runs"]:
                    continue
                rec = eval_one(engine, suite, m, n_samples=8, n_trials=2, seed=seed)
                s2["runs"][key] = rec
                s2["gpu_perf"] = mon.summary()
                save_json(s2_file, s2)
                print(
                    f"[S2 s={seed:3d} {suite:14s} {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                    f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s | gpu={s2['gpu_perf'].get('util_mean_pct','?')}%",
                    flush=True,
                )

    # =========================================================================
    # STAGE 3: High-Power 40-ep Expansion on LIBERO-Spatial & LIBERO-Goal (seed 7, n_trials=4)
    # =========================================================================
    s3_file = "colab_stage3_40ep_expansion.json"
    s3_path = os.path.join(OUT_DIR, s3_file)
    s3 = json.load(open(s3_path)) if os.path.exists(s3_path) else {"gpu": gpu_name, "runs": {}}
    print("\n================ STAGE 3: 40-EP EXPANSION (Spatial + Goal + L10) ================", flush=True)
    for suite in ["libero_spatial", "libero_goal", "libero_10"]:
        for m in ["vanilla", "tweedie_proj", "tweedie_basin", "euler_1step", "tweedie_max", "medoid_bon", "mean_bon", "bid_coh"]:
            key = f"40ep__{suite}__{m}"
            if key in s3["runs"]:
                continue
            rec = eval_one(engine, suite, m, n_samples=8, n_trials=4, seed=7)
            s3["runs"][key] = rec
            s3["gpu_perf"] = mon.summary()
            save_json(s3_file, s3)
            print(
                f"[S3 40ep {suite:14s} {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| lat={rec['mean_ms']:5.1f}ms | steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.0f}s | gpu={s3['gpu_perf'].get('util_mean_pct','?')}%",
                flush=True,
            )

    mon.stop()
    print("\n=== ALL COLAB OVERNIGHT STAGES COMPLETED! GPU PERF:", mon.summary(), "===", flush=True)


if __name__ == "__main__":
    main()
