#!/usr/bin/env python3
"""
Idea 6 Wave 2 (SmolVLA): Benamou-Brenier Dynamic OT Flow-TTS on LIBERO-Object & LIBERO-10.
Strict FP32, Bit-Exact Paired CRN, ZERO training, ZERO external verifier, Shared Prefix KV-Cache.

Tests 8 verifier-free strategies on the EXACT SAME N=8 base noise bank per replanning step:
  1) vanilla       : N=1 baseline (x_1[0])
  2) ot_energy_min : Ours-Pure — single-particle argmin Benamou-Brenier dynamic OT excess kinetic energy E_OT
  3) ot_basin_mean : Ours-Basin — lock OT-geodesic anchor i* = argmin E_OT, then OT-Boltzmann average ONLY
                     in-basin neighbors {j : d(a_j, a_{i*}) <= 0.5 * max_m d(a_m, a_{i*})} (0 magic thresholds!)
  4) straight_min  : Ours-1step — argmin 1-step terminal flow curvature ||(x1 - v1) - x0||_2
  5) ot_energy_max : Reverse causal ablation — argmax E_OT on exact same N=8 particles
  6) medoid_bon    : N=8 action-space L2 geometric medoid
  7) mean_bon      : N=8 action-space arithmetic mean (posterior mean / multimodal collapse baseline)
  8) bid_coh       : ICLR 2025 Bidirectional Decoding backward-coherence selector

Official LIBERO horizons: libero_object max_steps=280, libero_10 max_steps=520.
Incremental JSON flush after every strategy!
"""
import dataclasses
import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import tyro

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


@dataclasses.dataclass
class Args:
    suites: Tuple[str, ...] = ("libero_object", "libero_10")
    n_trials: int = 2       # 10 tasks x 2 eps = 20 paired CRN episodes per suite
    n_samples: int = 8
    seed: int = 7
    replan_steps: int = 10
    num_steps_wait: int = 10
    out_json: str = "/root/autodl-tmp/vla_shared/exp_d6_flow_tts/wave2_smolvla_obj_l10_ot.json"
    device: str = "cuda"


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


def select_ot_basin_mean(cands: np.ndarray, ot_excess: np.ndarray, replan_steps: int) -> Tuple[np.ndarray, int, float]:
    """
    Parameter-free mode-preserving OT-Geodesic Basin Mean:
      1) Anchor i* = argmin_i E_OT(i) (locks onto a single sharp on-manifold mode).
      2) Half-diameter basin B(i*) = {j : ||a_j - a_{i*}|| <= 0.5 * max_m ||a_m - a_{i*}||}.
         Provably separates two modes whenever inter-mode distance D > 3r, while keeping
         the central cluster in unimodal regimes.
      3) OT-Boltzmann average over B(i*) with scale-normalized weights exp(-(E_j - E_min)/(std(E)+eps)).
    """
    i_star = int(np.argmin(ot_excess))
    flat = cands[:, :replan_steps, :].reshape(cands.shape[0], -1)
    d_to_star = np.linalg.norm(flat - flat[i_star : i_star + 1], axis=-1)
    diam = float(d_to_star.max())
    if diam < 1e-8:
        return cands[i_star].copy(), int(cands.shape[0]), 0.0
    in_basin = d_to_star <= (0.5 * diam)
    in_basin[i_star] = True
    e_sub = ot_excess[in_basin]
    e_scale = float(np.std(ot_excess)) + 1e-6
    logits = -(e_sub - float(e_sub.min())) / e_scale
    w = np.exp(np.clip(logits, -20.0, 0.0))
    w = w / (w.sum() + 1e-12)
    chunk = np.tensordot(w, cands[in_basin], axes=(0, 0)).astype(np.float32)
    return chunk, int(in_basin.sum()), diam


class SmolVLAFlowOTEngine:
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
        print(f"Loaded SmolVLAFlowOTEngine FP32 in {time.time()-t0:.2f}s (K={self.num_steps})", flush=True)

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

        if method == "vanilla":
            x = noise_bank[:1].clone()
            for s in range(self.num_steps):
                t_val = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            chunk = self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
            torch.cuda.synchronize()
            return chunk, (time.perf_counter() - t0) * 1000.0, diag

        pp_n = pp.expand(n_samples, -1)
        pkv_n = _expand_pkv(pkv_1, n_samples)
        x_n = noise_bank.clone()
        v_sum = torch.zeros((n_samples, replan_steps, self.act_dim), dtype=torch.float32, device=self.device)
        v_sq_sum = torch.zeros((n_samples, replan_steps, self.act_dim), dtype=torch.float32, device=self.device)
        x0_1step = None

        for s in range(self.num_steps):
            t_val = torch.full((n_samples,), 1.0 + s * dt, dtype=torch.float32, device=self.device)
            v = self.model.denoise_step(pp_n, pkv_n, x_n, t_val)
            if s == 0:
                x0_1step = x_n - v
            v_sub = v[:, :replan_steps, :self.act_dim]
            v_sum += v_sub
            v_sq_sum += v_sub * v_sub
            x_n = x_n + dt * v

        cands = np.stack([self.post(x_n[i, :, :self.act_dim]).cpu().numpy().astype(np.float32) for i in range(n_samples)], axis=0)
        K = float(self.num_steps)
        v_mean = v_sum / K
        ot_excess = ((v_sq_sum / K) - (v_mean * v_mean)).clamp(min=0.0).sum(dim=(1, 2)).cpu().numpy()
        curv = torch.linalg.norm((x0_1step - x_n)[:, :replan_steps, :self.act_dim].reshape(n_samples, -1), dim=-1).cpu().numpy()

        diag["ot_min"] = float(ot_excess.min())
        diag["ot_max"] = float(ot_excess.max())

        if method == "ot_energy_min":
            chunk = cands[int(np.argmin(ot_excess))].copy()
        elif method == "ot_energy_max":
            chunk = cands[int(np.argmax(ot_excess))].copy()
        elif method == "ot_basin_mean":
            chunk, bsize, diam = select_ot_basin_mean(cands, ot_excess, replan_steps)
            diag["basin_size"] = float(bsize)
            diag["action_diam"] = float(diam)
        elif method == "straight_min":
            chunk = cands[int(np.argmin(curv))].copy()
        elif method == "mean_bon":
            chunk = cands.mean(axis=0).astype(np.float32)
        elif method == "medoid_bon":
            flat = cands[:, :replan_steps, :].reshape(n_samples, -1)
            dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).sum(axis=1)
            chunk = cands[int(np.argmin(dists))].copy()
        elif method == "bid_coh":
            if prev_tail is None:
                chunk = cands[int(np.argmin(ot_excess))].copy()
            else:
                L = min(len(prev_tail), replan_steps)
                coh = np.linalg.norm((cands[:, :L, :6] - prev_tail[None, :L, :6]).reshape(n_samples, -1), axis=-1)
                chunk = cands[int(np.argmin(coh))].copy()
        else:
            raise ValueError(f"Unknown method: {method}")

        torch.cuda.synchronize()
        return chunk, (time.perf_counter() - t0) * 1000.0, diag


def eval_suite_method(
    engine: SmolVLAFlowOTEngine,
    suite_name: str,
    method: str,
    args: Args,
) -> Dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = SUITE_MAX_STEPS[suite_name]
    t0 = time.time()
    succ = 0
    eps = []
    lats = []
    basin_sizes = []
    diams = []
    ot_mins = []

    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(args.n_trials):
                ep_seed = args.seed * 10000 + tid * 100 + ep
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(args.num_steps_wait):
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
                            method=method, n_samples=args.n_samples,
                            prev_tail=prev_tail, replan_steps=args.replan_steps,
                        )
                        lats.append(ms)
                        if "ot_min" in diag:
                            ot_mins.append(diag["ot_min"])
                        if "basin_size" in diag:
                            basin_sizes.append(diag["basin_size"])
                            diams.append(diag["action_diam"])
                        prev_tail = chunk[args.replan_steps : 2 * args.replan_steps].copy()
                        q = list(chunk[:args.replan_steps])
                        ci += 1
                    act = q.pop(0).tolist()
                    obs, _, done, _ = env.step(act)
                    if done:
                        break
                succ += int(done)
                eps.append({"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1})
        finally:
            env.close()

    sr = round(100.0 * succ / max(len(eps), 1), 2)
    rec = {
        "sr_pct": sr,
        "succ": succ,
        "n": len(eps),
        "mean_ms": round(float(np.mean(lats)), 1),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }
    if ot_mins:
        rec["mean_ot_min"] = round(float(np.mean(ot_mins)), 5)
    if basin_sizes:
        rec["mean_basin_size"] = round(float(np.mean(basin_sizes)), 2)
        rec["mean_action_diam"] = round(float(np.mean(diams)), 4)
    return rec


def main(args: Args):
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    engine = SmolVLAFlowOTEngine(args.device)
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

    for suite in args.suites:
        out["results"][suite] = {}
        print(f"\n=== Suite: {suite} (N={args.n_samples}, max_steps={SUITE_MAX_STEPS[suite]}) ===", flush=True)
        for m in methods:
            rec = eval_suite_method(engine, suite, m, args)
            out["results"][suite][m] = rec
            van_sr = out["results"][suite]["vanilla"]["sr_pct"]
            extra = f" | basin={rec['mean_basin_size']:.2f}" if "mean_basin_size" in rec else ""
            print(
                f"  [{suite:14s} | {m:14s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                f"| delta={rec['sr_pct'] - van_sr:+5.1f}pp | lat={rec['mean_ms']:5.1f}ms "
                f"| steps={rec['mean_steps']:5.1f} | wall={rec['wall_s']:.1f}s{extra}",
                flush=True,
            )
            out["total_wall_s"] = round(time.time() - t_all, 1)
            with open(args.out_json, "w") as f:
                json.dump(out, f, indent=2)

    print(f"\n=== WAVE 2 SMOLVLA OT-FLOW-TTS DONE ({out['total_wall_s']}s) -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
